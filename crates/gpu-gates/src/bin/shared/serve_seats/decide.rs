//! `bloomery-serve --model decide` — a decision model's HTTP API: one prompt
//! pass a request through the backbone (the model file, whole on one card),
//! the model's head on the host, an answer body out (`serve::decide`).
//!
//!     bloomery-serve [--model decide] (-m PATH | --hf <repo>[:<quant>])
//!                    [--head <weights> [--head-config <file>]]
//!                    [--mmproj FILE | --no-mmproj] [--image-min-tokens N]
//!                    [--image-max-tokens N]
//!                    [--host 127.0.0.1] [--port 8080] [--ctx C] [-ub N | --ubatch-size N]
//!
//! A decision model is named by its head (`serve::decide::pick`): `--head`,
//! or, under `--hf` with no `--head`, the head repo of the row whose model
//! card the `--hf` repo's card names as the model it quantizes
//! (`model_file::quantized_from`), fetched into the cache with its config;
//! or a model file that carries its head (`Row::in_file`), which needs no
//! flag: llama.cpp's `clef` layout (the architecture names the row, and the
//! head is read from the file's tensors; a `--head` beside it names the head
//! instead, the file's trunk and the given head), or a file whose
//! `<arch>.decision.type` names the row (`lev`: the file's own language-model
//! head, its `systemone` template and its temperatures are the model, and a
//! head flag beside it is refused). A decision type no row serves (`kev`) is
//! refused by name. The head's config (`--head-config`, else the row's config
//! file beside the weights) picks the row of [`ROWS`]; a config no row knows
//! is refused by name, listing the rows. The server takes `-m`/`--hf` out
//! before this seat parses (its module doc); `--ctx-size` and `-c` are
//! `--ctx` under llama-server's spellings. Unset, `--ctx` is the seats'
//! fit (`generate::choose_ctx`, one slot): the file's trained context, or the
//! largest context under it whose whole load the card holds, one `ctx` line
//! naming the rule. A set value is that one context; a share past
//! the limit is refused by name before the load.
//!
//! The backbone is a dense whole load, so its prompt ubatch is part of the card's verdict
//! (`ubatch_pick`, as the qwen3 seat's dense file): `-ub`/`--ubatch-size` (else
//! `BLOOMERY_QWEN3_UBATCH`) is the size, taken exactly and refused by name when the whole load does not fit
//! it; unset, it is the largest of 4096, 2048, 1024 and 512 whose whole need fits at the context, one
//! `ubatch` line on stderr naming the rule, beside the `whole fit` line.
//!
//! Before any load the seat refuses by name a file whose architecture is
//! not one of the row's backbones; then, on a worker thread that owns the
//! card, it opens the head (a head read from the model file is named by the
//! model file in the record and in `/props`), refuses a head whose width is
//! not the file's `embedding_length`, opens the tokenizer and the backbone
//! ([`BODIES`]), and prints its `listening` record on stderr
//! (`record::LISTENING_DECIDE`),
//! naming the model, quant, head, row and the address, P the bound port
//! (`--port 0` binds a free one). Requests are POSTed to the row's routes and answered one at a
//! time by the row's own part ([`Decision`]), which runs the backbone
//! through [`Backbone::hidden`] (from a reset). `/props` carries the
//! server's `engine` object, as every seat's (its version names the build's
//! commit), and names the model and head file names, the quant (the GGUF's
//! `general.file_type` by llama.cpp's name for the number, or the census of
//! its tensor types when the file names none), the row and its routes. An unknown flag or a missing value
//! is refused by name; any other flag given twice takes its last value.
//!
//! Image input is a row's own (`Decision::takes_images`: Clef's) and needs an
//! encoder file: `--mmproj FILE`, or under `--hf` the repo's own projector
//! (`model_file::hf_projector`) unless `--no-mmproj` says none. The file is opened
//! and held against the backbone's embedding width, vocabulary and rope before
//! any load ([`vision_seat::Projector`]), the tower is seated
//! ([`vision_seat::encoder_seat`]: a card off the plan, else a reserve on the
//! backbone's card that the backbone's whole-fit verdict counts; the
//! `vision_seat` record names the seat), the backbone opens with sequences
//! that take a media call, and the tower loads after it: the `vision` record
//! follows. A request with images then runs the tower,
//! reads its rows back and runs the backbone's media call
//! ([`Backbone::hidden_media`]); a request with none runs the text call, as
//! on a server with no encoder. `--mmproj` or an image limit beside a row that
//! takes no images, or on a build without the `vision` feature, is refused by
//! name.

use std::collections::BTreeMap;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use bloomery_gpu::GpuError;
use bloomery_gpu::arch::qwen3moe::{Body35, PrefillPath, Qwen35moeModel};
use bloomery_gpu::media::{ImageSpan, MediaBody};
use bloomery_gpu_gates::beside::{self, Beside};
use bloomery_gpu_gates::bind::arm_screen;
use bloomery_gpu_gates::generate::{Place, choose_ctx};
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::vision_seat::{self, EncoderSeat, TextFacts};
use bloomery_gpu_gates::{GateError, model_file, ref_model_path};
use cuda_core::CudaContext;
use decision::release::{clef, lev, nemotron};
use gguf::Split;
use model::arch::is_qwen35_body;
use model::placement::workstation::CardSpec;
use serde_json::{Value, json};
use serve::ServeError;
use serve::decide::{
    Decide, DecideError, DecideServer, Decided, HeadFrom, HeadRepo, HeadSource, InFile, Row, Seated,
};
use serve::media::{MediaModel, Prepared};
use tokenizer::Tokenizer;

use crate::{clef_seat, lev_seat, nemotron_decision_seat};

#[allow(
    clippy::duplicate_mod,
    reason = "three seats of one bin include this file"
)]
#[path = "../ubatch_rule.rs"]
mod ubatch_rule;
use ubatch_rule::ubatch_rule;

/// The seat's record bin name, the `listening` record's head.
const WHAT: &str = "bloomery-serve-decide";

const USAGE: &str = "usage: bloomery-serve [--model decide] (-m PATH | --hf <repo>[:<quant>]) \
                     [--head <weights> [--head-config <file>]] [--mmproj FILE | --no-mmproj] \
                     [--image-min-tokens N] [--image-max-tokens N] [--host H] [--port P] \
                     [--ctx C] [-ub N | --ubatch-size N] [--api-key KEY] [--api-key-file FNAME]";

/// A row's own part, opened from its head's source: its weights and config files, or the model
/// file that carries the head.
pub type Open = fn(HeadSource<'_>) -> Result<Box<dyn Decision>, GateError>;

/// Where this seat's head comes from: `serve::decide::pick` over [`ROWS`].
pub type Pick = HeadFrom<'static, Open>;

/// The decision models this seat serves, one row each.
pub const ROWS: &[Row<Open>] = &[
    Row {
        name: clef::NAME,
        routes: clef::ROUTES,
        backbones: clef::BACKBONES,
        in_file: &[InFile::Arch(clef::LAYOUT_ARCH)],
        head: Some(HeadRepo {
            repo: clef::HEAD_REPO,
            quant_repo: clef::QUANT_REPO,
            file: clef::HEAD_FILE,
            config_file: clef::HEAD_CONFIG,
            knows: clef::knows,
        }),
        unserved: clef::UNSERVED,
        open: clef_seat::open,
    },
    Row {
        name: lev::NAME,
        routes: lev::ROUTES,
        backbones: lev::BACKBONES,
        in_file: &[InFile::Decision(lev::DECISION_TYPE)],
        head: None,
        unserved: &[],
        open: lev_seat::open,
    },
    Row {
        name: nemotron::NAME,
        routes: nemotron::ROUTES,
        backbones: nemotron::BACKBONES,
        in_file: &[InFile::Decision(nemotron::DECISION_TYPE)],
        head: None,
        unserved: &[],
        open: nemotron_decision_seat::open,
    },
];

/// A decision model's own part, opened: its head, and how a request body
/// becomes an answer.
pub trait Decision {
    /// The hidden width the head reads.
    fn hidden_size(&self) -> usize;
    /// Whether the row answers a request that carries images, which the seat's encoder serves
    /// ([`Backbone::media`]); a row that does not has no encoder opened for it.
    fn takes_images(&self) -> bool {
        false
    }
    /// The answer to one request body; the backbone is the seat's.
    fn decide(&mut self, body: &str, on: &mut Backbone) -> Result<Decided, DecideError>;
}

/// The backbone's hidden-state call, which a body with a `prefill_hidden`
/// gives.
pub trait Hidden {
    /// Back to position 0.
    fn reset(&mut self) -> Result<(), GpuError>;
    /// Every position's final-norm hidden state of `ids` from where the
    /// model stands, `ids.len()` rows of its width.
    fn prefill_hidden(&mut self, ids: &[u32]) -> Result<Vec<f32>, GpuError>;
    /// The last of [`Hidden::prefill_hidden`]'s rows.
    fn last_hidden(&mut self, ids: &[u32]) -> Result<Vec<f32>, GpuError> {
        let mut rows = self.prefill_hidden(ids)?;
        let width = rows.len() / ids.len().max(1);
        Ok(rows.split_off(rows.len() - width))
    }
    /// [`Hidden::prefill_hidden`] with `spans`' rows in place of their positions' embeddings and
    /// the sequence's rotation table shifted by them (a model opened for media).
    fn prefill_hidden_media(
        &mut self,
        ids: &[u32],
        spans: &[ImageSpan<'_>],
    ) -> Result<Vec<f32>, GpuError>;
    /// The model's own CUDA context, which a tower call on another card binds back to.
    fn context(&self) -> &Arc<CudaContext>;
}

impl Hidden for Qwen35moeModel {
    fn reset(&mut self) -> Result<(), GpuError> {
        Qwen35moeModel::reset(self)
    }

    fn prefill_hidden(&mut self, ids: &[u32]) -> Result<Vec<f32>, GpuError> {
        Qwen35moeModel::prefill_hidden(self, ids, PrefillPath::Auto)
    }

    fn prefill_hidden_media(
        &mut self,
        ids: &[u32],
        spans: &[ImageSpan<'_>],
    ) -> Result<Vec<f32>, GpuError> {
        <Body35 as MediaBody>::prefill_hidden_media(self, ids, spans)
    }

    fn context(&self) -> &Arc<CudaContext> {
        self.gpu().context()
    }
}

/// What the command line asks of a body's size.
#[derive(Clone, Copy, Debug)]
pub struct CtxAsk {
    /// Set `--ctx`, the one context. `None` takes the seats' fit.
    pub ctx: Option<usize>,
    /// `-ub`, the prompt ubatch the user names.
    pub ubatch: Option<usize>,
}

/// A backbone body: the file architectures it opens, the context and prompt ubatch it runs at on
/// the card (chosen with the image encoder's seat beside it), and its open at them.
struct Body {
    opens: fn(&str) -> bool,
    settle: Settle,
    open: OpenBody,
}

type Settle = fn(&Split, &CtxAsk, Option<&EncoderSeat>) -> Result<(usize, usize), GateError>;

/// A body opened from a file for a context of `ctx` positions, its hidden-state call and the file;
/// `Some` seat is the image encoder's, whose reserve the whole-fit verdict counts and whose
/// presence makes the sequences take a media call.
type OpenBody = fn(
    &Path,
    (usize, usize),
    Option<&EncoderSeat>,
) -> Result<(Box<dyn Hidden>, Arc<Split>), GateError>;

/// The bodies a backbone can be.
const BODIES: &[Body] = &[
    Body {
        opens: is_qwen35_body,
        settle: settle_qwen35,
        open: open_qwen35,
    },
    Body {
        opens: nemotron_decision_seat::opens,
        settle: |file, asked, _| nemotron_decision_seat::settle(file, asked, card()?),
        open: |path, (ctx, _), _| nemotron_decision_seat::open_encoder(path, ctx, card()?),
    },
];

/// The card a backbone loads on.
fn card() -> Result<CardSpec, GateError> {
    let census = bloomery_gpu_gates::gpu_census::census()?;
    Ok(Place::A.on(&census)?.card_specs()?[0])
}

/// The seats' fit of a Qwen3.5 dense file: the largest context, and the prompt ubatch, whose whole
/// load the card holds beside the image encoder's reserve.
fn settle_qwen35(
    file: &Split,
    asked: &CtxAsk,
    image: Option<&EncoderSeat>,
) -> Result<(usize, usize), GateError> {
    let card = card()?;
    let reserve = Beside {
        image: image.and_then(|s| s.reserve),
        embedding: None,
    };
    let rule = ubatch_rule(asked.ubatch)?;
    let chosen = choose_ctx(
        file,
        (asked.ctx, 1),
        (None, None),
        |c| -> Result<_, GateError> {
            let ctx = usize::try_from(c).map_err(|e| format!("a context of {c} positions: {e}"))?;
            let shape = crate::qwen35_open::open_shape(ctx, image.is_some());
            crate::qwen35_open::probe_whole(file, shape, card, rule, &|machine| {
                beside::reserve_on(machine, reserve);
            })
        },
    )?;
    eprintln!("{}", chosen.line());
    Ok((usize::try_from(chosen.slot_ctx)?, chosen.plan))
}

/// A Qwen3.5 dense file (`qwen35`, or `clef` with its head beside the trunk)
/// whole on one card, the open [`crate::qwen35_open::open_shape`] names at
/// the prompt ubatch the seat settled for `(ctx, ubatch)`.
fn open_qwen35(
    path: &Path,
    (ctx, ubatch): (usize, usize),
    image: Option<&EncoderSeat>,
) -> Result<(Box<dyn Hidden>, Arc<Split>), GateError> {
    let reserve = Beside {
        image: image.and_then(|s| s.reserve),
        embedding: None,
    };
    let (model, split) =
        crate::qwen35_open::open_seated(path, ctx, ubatch, image.is_some(), &|machine| {
            beside::reserve_on(machine, reserve);
        })?;
    Ok((Box::new(model), Arc::new(split)))
}

/// What the seat opened from the model file, lent to the row's own part
/// for each request.
pub struct Backbone {
    body: Box<dyn Hidden>,
    /// The model file (the head's output rows read it).
    pub file: Arc<Split>,
    pub tokenizer: Tokenizer,
    /// The context the cache was sized for.
    pub ctx: usize,
    /// The server's name for the model (the `--hf` repo, else the file
    /// name): the `model` an answer carries, as llama.cpp's server answers.
    pub name: String,
    /// The resident image encoder under `--mmproj`.
    vision: Option<image::Vision>,
}

/// One prepared image of a media call: where its span starts in the call's ids and what the
/// model's prepare made of it.
#[derive(Clone, Copy)]
pub struct Placed<'a> {
    pub at: usize,
    pub prepared: &'a Prepared,
}

impl Backbone {
    /// Every position's final-norm hidden state of `ids`, from a reset, and
    /// the prompt pass's wall in ms (the reset left out).
    pub fn hidden(&mut self, ids: &[u32]) -> Result<(Vec<f32>, f64), GpuError> {
        self.body.reset()?;
        let t = Instant::now();
        let hidden = self.body.prefill_hidden(ids)?;
        Ok((hidden, t.elapsed().as_secs_f64() * 1e3))
    }

    /// The last position's final-norm hidden state of `ids` and the pass's wall, as
    /// [`Backbone::hidden`].
    pub fn last_hidden(&mut self, ids: &[u32]) -> Result<(Vec<f32>, f64), GpuError> {
        self.body.reset()?;
        let t = Instant::now();
        let last = self.body.last_hidden(ids)?;
        Ok((last, t.elapsed().as_secs_f64() * 1e3))
    }

    /// The model's image input, by which a request's images are prepared and laid out in its
    /// ids; `None` on a server with no encoder.
    pub fn media(&self) -> Option<&dyn MediaModel> {
        self.vision.as_ref().map(image::Vision::media_ref)
    }

    /// [`Backbone::hidden`] of `ids` whose image spans `images` place: each image encoded on the
    /// resident tower and read back ([`vision_seat::Resident::encode`]), then one media call with
    /// the rows spliced in, each span carrying its image's grid, which reads the hidden states,
    /// not a prompt call's argmax ([`vision_seat::Encoded::prompt`] is the argmax call). The
    /// hidden states, the media call's wall and the tower's wall (encode and readback) in ms.
    pub fn hidden_media(
        &mut self,
        ids: &[u32],
        images: &[Placed<'_>],
    ) -> Result<(Vec<f32>, f64, f64), GateError> {
        let tower = self
            .vision
            .as_mut()
            .ok_or("an image request on a server with no encoder (--mmproj)")?;
        self.body.reset()?;
        let t = Instant::now();
        let encoded = tower.encode(
            self.body.context(),
            images
                .iter()
                .map(|i| vision_seat::Image::of(i.at, i.prepared)),
        )?;
        let tower_ms = t.elapsed().as_secs_f64() * 1e3;
        let spans = encoded.rows().image_spans();
        let t = Instant::now();
        let hidden = self.body.prefill_hidden_media(ids, &spans)?;
        Ok((hidden, t.elapsed().as_secs_f64() * 1e3, tower_ms))
    }
}

/// The seat's image encoder: the encoder file opened and seated before the backbone loads
/// ([`vision_seat::open_seat`], in [`open_image`]), its tower loaded after
/// ([`vision_seat::Resident::open`]). The row width is the tower's: [`open_image`] holds the
/// encoder's aligner rows to the backbone's embedding width.
#[cfg(feature = "vision")]
mod image {
    pub use bloomery_gpu_gates::vision_seat::Resident as Vision;
}

/// The seat of a build with no `vision` feature: no tower is ever loaded ([`open_image`] refuses
/// an encoder or a limit by name before the load).
#[cfg(not(feature = "vision"))]
mod image {
    use bloomery_gpu_gates::GateError;
    use std::time::Instant;

    use bloomery_gpu_gates::vision_seat::{Encoded, Image, Opened, ScratchHome};
    use cuda_core::CudaContext;
    use serve::media::MediaModel;

    pub enum Vision {}

    impl Vision {
        pub fn open(_: &CudaContext, _: &Opened) -> Result<Vision, GateError> {
            Err(NO_IMAGES.into())
        }

        pub fn announce(&self, _: &Opened, _: ScratchHome, _: Instant) {
            match *self {}
        }

        pub fn media_ref(&self) -> &dyn MediaModel {
            match *self {}
        }

        pub fn encode<'a>(
            &mut self,
            _: &CudaContext,
            _: impl IntoIterator<Item = Image<'a>>,
        ) -> Result<Encoded, GateError> {
            match *self {}
        }
    }

    /// The refusal of an encoder in a build without the `vision` feature.
    pub const NO_IMAGES: &str =
        "--mmproj: this build takes no images (built without the vision feature)";
}

pub(crate) struct Args {
    host: String,
    port: u16,
    ctx: Option<usize>,
    /// `-ub`/`--ubatch-size`: the prompt ubatch the user names.
    ubatch: Option<usize>,
    /// The image-input flags: `--mmproj` is the encoder file whose images the seat serves, else
    /// the `--hf` repo's projector unless `--no-mmproj`.
    vision: vision_seat::Flags,
    /// `--api-key`/`--api-key-file`: the keys every request is checked
    /// against ([`serve::flag::ApiKeys`]).
    api_keys: serve::flag::ApiKeys,
}

fn parse_args(args: &[String]) -> Result<Args, GateError> {
    let mut a = Args {
        host: "127.0.0.1".to_owned(),
        port: 8080,
        ctx: None,
        ubatch: None,
        vision: vision_seat::Flags::default(),
        api_keys: serve::flag::ApiKeys::default(),
    };
    let mut it = args.iter().map(String::as_str);
    while let Some(flag) = it.next() {
        if flag == "--help" || flag == "-h" {
            return Err(USAGE.into());
        }
        if a.vision.take(flag, &mut it)? {
            continue;
        }
        let v = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value, or is unknown: {USAGE}"))?;
        match flag {
            "--host" => a.host = v.to_owned(),
            "--port" => a.port = v.parse().map_err(|e| format!("--port {v:?}: {e}"))?,
            f if serve::flag::CTX.contains(&f) => match v.parse::<usize>() {
                Ok(n) if n > 0 => a.ctx = Some(n),
                _ => {
                    return Err(
                        format!("{flag} takes a whole number of at least 1, not {v:?}").into(),
                    );
                }
            },
            f if serve::flag::UBATCH.contains(&f) => match v.parse::<usize>() {
                Ok(n) if n > 0 => a.ubatch = Some(n),
                _ => {
                    return Err(
                        format!("{flag} takes a whole number of at least 1, not {v:?}").into(),
                    );
                }
            },
            f if serve::flag::KEYS.contains(&f) => a.api_keys.add(f, v)?,
            f if serve::flag::CACHE.contains(&f) => {
                return Err(format!(
                    "{f}: the decide seat answers one decision a request: it keeps no prompt \
                     cache, K/V floor or checkpoint (it has no row in docs/support.tsv), so it \
                     takes none of the cache flags"
                )
                .into());
            }
            other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
        }
    }
    Ok(a)
}

/// llama.cpp's names for the numbers `general.file_type` takes (`llama_ftype` in its `include/llama.h`,
/// `LLAMA_FTYPE_MOSTLY_` left off).
fn ftype_name(v: u64) -> Option<&'static str> {
    Some(match v {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        42 => "F8_E4M3",
        _ => return None,
    })
}

/// What `/props` says of a file whose `general.file_type` is `v`: llama.cpp's name for the number, and
/// `file_type <v>` for one it has none for. At 19 to 29 the number stands beside the name: a file mixed by
/// another tool carries one of these for the type it is nearest to, so the name is the number's and
/// can differ from the one the file goes by.
fn file_type_word(v: u64) -> String {
    match ftype_name(v) {
        Some(name) if (19..=29).contains(&v) => format!("file_type {v} (llama.cpp's {name})"),
        Some(name) => name.to_owned(),
        None => format!("file_type {v}"),
    }
}

/// The quant word `/props` gives: [`file_type_word`] of `general.file_type`, else the census of the
/// tensor types, `<type>×<count>` by type.
fn quant(split: &Split) -> String {
    if let Some(v) = split
        .value("general.file_type")
        .and_then(gguf::Value::as_unsigned)
    {
        return file_type_word(v);
    }
    let mut census = BTreeMap::new();
    for (_, t) in split.iter_tensors() {
        *census.entry(t.ty.to_string()).or_insert(0usize) += 1;
    }
    census
        .iter()
        .map(|(ty, n)| format!("{ty}×{n}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn base_name(p: &Path) -> String {
    p.file_name().map_or_else(
        || p.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// What the worker opens: the model file, its name, architecture and width,
/// the head's two files (none when the model file carries the head), the
/// row's `open` and the context.
struct Load {
    model: PathBuf,
    name: String,
    arch: String,
    width: u64,
    head: Option<(PathBuf, PathBuf)>,
    open: Open,
    asked: CtxAsk,
    /// The row's name, which a refusal names.
    row: &'static str,
    vision: vision_seat::Flags,
}

impl Load {
    /// Where the row opens its head from.
    fn head_source(&self) -> HeadSource<'_> {
        match &self.head {
            Some((head, config)) => HeadSource::Files { head, config },
            None => HeadSource::InFile(&self.model),
        }
    }

    /// The file that holds the head.
    fn head_file(&self) -> &Path {
        self.head.as_ref().map_or(&self.model, |(head, _)| head)
    }
}

type Job = (String, Sender<Result<Decided, DecideError>>);

/// The server's side: requests go to the worker thread that owns the card,
/// one at a time.
struct Seat {
    jobs: Sender<Job>,
    props: Value,
}

impl Decide for Seat {
    fn decide(&mut self, body: &str) -> Result<Decided, DecideError> {
        let (tx, rx) = mpsc::channel();
        let gone = || DecideError::Engine("the backbone's worker thread has ended".to_owned());
        self.jobs.send((body.to_owned(), tx)).map_err(|_| gone())?;
        rx.recv().map_err(|_| gone())?
    }

    fn props(&self) -> Value {
        self.props.clone()
    }
}

/// The encoder of the image input the flags ask for, opened and held against the backbone
/// before any of it loads: `--mmproj`'s file, else (under `--hf`, with no `--no-mmproj`) the
/// projector the repo holds beside the model. `None` serves no image. A row that takes no images
/// refuses a file or a limit by name.
fn open_image(
    l: &Load,
    row: &dyn Decision,
    tokenizer: &Tokenizer,
) -> Result<Option<vision_seat::Opened>, GateError> {
    l.vision
        .check_before_model(bloomery_gpu_gates::model_file::hf_repo().is_some())?;
    let given = l.vision.mmproj()?;
    if !row.takes_images() {
        if given.is_some() || l.vision.sets_limits() {
            return Err(format!(
                "--mmproj and the image limits: the {} row's part answers no request with images",
                l.row
            )
            .into());
        }
        return Ok(None);
    }
    let split = Split::open(&l.model).map_err(|e| format!("open {}: {e}", l.model.display()))?;
    // Every Qwen3.5 attention layer rotates by IMROPE over the file's sections.
    let text = TextFacts::of_imrope(&model::arch::spec(&split)?.spec)?;
    let file = l.vision.encoder_for(
        true,
        &l.model,
        text.n_embd,
        &[vision::arch::qwen3vl::PROJECTOR_TYPE],
    )?;
    vision_seat::open_seat(
        &l.vision,
        file.as_deref(),
        Place::A,
        &[vision::arch::qwen3vl::PROJECTOR_TYPE],
        &text,
        &|id| tokenizer.text(id).map(str::to_owned),
    )
}

/// The tower of `at`'s file on its seat's card, `model` (the backbone's own context) bound back;
/// the `vision` record names the card, the seat and the bytes.
fn open_encoder(model: &CudaContext, at: &vision_seat::Opened) -> Result<image::Vision, GateError> {
    let t = Instant::now();
    let tower = image::Vision::open(model, at)?;
    tower.announce(at, vision_seat::ScratchHome::Own, t);
    Ok(tower)
}

/// Opens the head, checks its width, chooses the context (the seats' fit,
/// the encoder's reserve in the probe), opens the tokenizer and the backbone
/// on this thread, and reports the open (the quant word and that context, or
/// why not) on `ready`, then answers `jobs` until the server drops its sender.
fn work(l: &Load, ready: &Sender<Result<(String, usize), String>>, jobs: &Receiver<Job>) {
    let opened = (|| -> Result<(Box<dyn Decision>, Backbone, String, usize), GateError> {
        let head = (l.open)(l.head_source())?;
        if u64::try_from(head.hidden_size())? != l.width {
            return Err(format!(
                "{}: the head reads hidden states of width {}, and the backbone {} gives {}",
                l.head_file().display(),
                head.hidden_size(),
                l.model.display(),
                l.width
            )
            .into());
        }
        let tokenizer = model_file::with_tokenizer(&l.model, |_, t| t.clone())?;
        let image = open_image(l, &*head, &tokenizer)?;
        if let Some(at) = &image {
            vision_seat::seat_record(at).eprint();
        }
        let body = BODIES
            .iter()
            .find(|b| (b.opens)(&l.arch))
            .ok_or_else(|| format!("no backbone body opens a {} file", l.arch))?;
        // The fit sees the image encoder's reserve, which the open counts too.
        let seat = image.as_ref().map(|o| &o.seat);
        let (ctx, ubatch) =
            model_file::with_header(&l.model, |file| (body.settle)(file, &l.asked, seat))??;
        let (body, file) = (body.open)(&l.model, (ctx, ubatch), seat)?;
        let vision = image
            .as_ref()
            .map(|at| open_encoder(body.context(), at))
            .transpose()?;
        let q = quant(&file);
        let on = Backbone {
            body,
            file,
            tokenizer,
            ctx,
            name: l.name.clone(),
            vision,
        };
        Ok((head, on, q, ctx))
    })();
    let model = match opened {
        Ok((head, on, q, ctx)) => {
            let _ = ready.send(Ok((q, ctx)));
            (head, on)
        }
        Err(e) => {
            let _ = ready.send(Err(e.to_string()));
            return;
        }
    };
    answer_jobs(model, jobs, |(head, on), body| head.decide(body, on));
}

/// Answers each of `jobs` with `decide` on `model`, one at a time, until the server drops its
/// sender, which it does only on its way to the process exit. The model is left to that exit on
/// every way this ends: its Drop frees through the device driver, which the exit tears down, and
/// a `decide` that panics answers its request by dropping its reply, after which the server may
/// stop and exit at once.
fn answer_jobs<M>(
    model: M,
    jobs: &Receiver<Job>,
    decide: impl Fn(&mut M, &str) -> Result<Decided, DecideError>,
) {
    let mut model = ManuallyDrop::new(model);
    for (body, reply) in jobs {
        let _ = reply.send(decide(&mut *model, &body));
    }
}

/// The head's weights and config `from` names, with its row: `--head` and
/// the row its config picks, or the row's head fetched from its repo,
/// whose config that row must know; none for a row whose model file carries
/// the head.
type HeadFiles = (&'static Row<Open>, Option<(PathBuf, PathBuf)>);

fn head_files(from: Pick) -> Result<HeadFiles, GateError> {
    match from {
        HeadFrom::InFile(row) => Ok((row, None)),
        HeadFrom::Given { head, config } => {
            let (row, config) = serve::decide::row_of_config(ROWS, &head, config.as_deref())?;
            Ok((row, Some((head, config))))
        }
        HeadFrom::Fetch(row) => {
            let repo = row
                .head
                .as_ref()
                .ok_or_else(|| format!("the {} row has no head repo to fetch", row.name))?;
            let mut files =
                model_file::fetch_exact(repo.repo, &[repo.file, repo.config_file])?.into_iter();
            let (Some(head), Some(config)) = (files.next(), files.next()) else {
                return Err(format!(
                    "{}: the head's fetch returned fewer than two files",
                    repo.repo
                )
                .into());
            };
            let text = std::fs::read_to_string(&config)
                .map_err(|e| format!("{}: {e}", config.display()))?;
            (repo.knows)(&text).map_err(|e| {
                format!(
                    "{}: the {} row does not know its own repo's head config: {e}",
                    config.display(),
                    row.name
                )
            })?;
            Ok((row, Some((head, config))))
        }
    }
}

/// The levers this seat acts on.
const ACTS_ON: &[&str] = &[bloomery_levers::SCREEN, ubatch_rule::UBATCH_ENV];

/// A decision seat serves its row's routes and cannot hold an embedding model beside it.
pub fn check_side(side: &bloomery_gpu_gates::side_seat::Flags) -> Result<(), GateError> {
    if side.names() {
        return Err(
            "--embd-model: the decide seat answers its row's POST routes and no embeddings route"
                .into(),
        );
    }
    Ok(())
}

/// The levers, flags and ubatch size ([`ubatch_rule`]) [`run`] reads, checked before the model is
/// fetched ([`bloomery_gpu_gates::bind::check_seat`]). No llama-server placement flag hands this seat a
/// lever, so its levers are read whatever the other flags.
pub(crate) fn check(
    args: &[String],
    from_repo: bool,
) -> Result<bloomery_gpu_gates::bind::CheckedSeat<Args>, GateError> {
    bloomery_gpu_gates::bind::check_seat(Some(ACTS_ON), args, |args, _levers| {
        let a = parse_args(args)?;
        a.vision.check_before_model(from_repo)?;
        ubatch_rule(a.ubatch)?;
        Ok(a)
    })
}

/// Opens the model `from` names and serves until the listener fails; `Ok`
/// carries why the server ended. `hf` is the repo (`owner/name`) the model
/// file came from under `--hf`: the model's name, else its file name.
pub fn run(args: &[String], from: Pick, hf: Option<&str>) -> Result<ServeError, GateError> {
    record::at_main_with_flags(WHAT, record::BLOOMERY_SERVE_DECIDE, |flag| {
        bloomery_gpu_gates::llama_launch::serve_option(args, flag)
    });
    let (a, levers) = check(args, bloomery_gpu_gates::model_file::hf_repo().is_some())?.run();

    arm_screen(levers.screen());
    let (row, head) = head_files(from)?;
    let model = ref_model_path()?;
    let (arch, width) = model_file::with_header(&model, |split| {
        let arch = split.architecture().unwrap_or("<missing>").to_owned();
        (arch, split.arch_get_u64("embedding_length"))
    })?;
    if !row.backbones.contains(&arch.as_str()) {
        return Err(format!(
            "{} is a {arch} file, and the {} row's head reads the hidden states of {}",
            model.display(),
            row.name,
            row.backbones.join(" or ")
        )
        .into());
    }
    let width = width.ok_or_else(|| format!("{}: no {arch}.embedding_length", model.display()))?;
    let model_name = base_name(&model);
    let head_name = head
        .as_ref()
        .map_or_else(|| model_name.clone(), |(h, _)| base_name(h));
    let name = hf.map_or_else(|| model_name.clone(), str::to_owned);
    let addr = format!("{}:{}", a.host, a.port);
    let load = Load {
        model,
        name: name.clone(),
        arch,
        width,
        head,
        open: row.open,
        asked: CtxAsk {
            ctx: a.ctx,
            ubatch: a.ubatch,
        },
        row: row.name,
        vision: a.vision,
    };
    let (ready_tx, ready_rx) = mpsc::channel();
    let (jobs, jobs_rx) = mpsc::channel::<Job>();
    let worker = std::thread::Builder::new()
        .name("decide-backbone".to_owned())
        .spawn(move || work(&load, &ready_tx, &jobs_rx))?;
    let (quant, ctx) = match ready_rx.recv() {
        Ok(Ok(opened)) => opened,
        Ok(Err(e)) => return Err(e.into()),
        Err(_) => {
            return Err(match worker.join() {
                Err(_) => "the backbone's worker thread panicked while opening".into(),
                Ok(()) => "the backbone's worker thread ended before opening".into(),
            });
        }
    };
    let props = json!({
        "model": model_name,
        "quant": quant,
        "head": head_name,
        "row": row.name,
        "routes": row.routes,
    });
    let seated = Seated {
        routes: row.routes,
        name,
        n_ctx: ctx,
    };
    let decider = Box::new(Seat { jobs, props });
    // A start by an agent bound its listener before the fetch (`start::bind_early`); the server
    // takes that socket over.
    let early = bloomery_gpu_gates::start::take_early(&a.host, a.port)
        .map_err(|e| format!("bind {addr}: {e}"))?;
    let server = match early {
        Some(listener) => DecideServer::bind_listener(listener, &seated, decider, a.api_keys),
        None => DecideServer::bind_with_keys(addr.as_str(), &seated, decider, a.api_keys),
    }
    .map_err(|e| format!("bind {addr}: {e}"))?;
    // The bound address: `--port 0` binds a free port.
    let bound = server.local_addr()?;
    Record::new(&record::LISTENING_DECIDE)
        .w("model", &model_name)
        .w("quant", &quant)
        .w("head", &head_name)
        .w("row", row.name)
        .w("addr", bound)
        .eprint();
    Ok(server.run())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    /// A file type of 19 to 29 is told as the number with llama.cpp's name for it, a plain one by its
    /// name, one without a name by the number. Mutants: the name alone at 19 (an IQ2_XS mix that
    /// carries 19 reads as an IQ2_XXS file); 23 and 26 swapped; 40 and 41 swapped.
    #[test]
    fn a_file_type_is_llama_cpps_name_for_the_number() {
        for (v, want) in [
            (15, "Q4_K_M"),
            (18, "Q6_K"),
            (19, "file_type 19 (llama.cpp's IQ2_XXS)"),
            (20, "file_type 20 (llama.cpp's IQ2_XS)"),
            (23, "file_type 23 (llama.cpp's IQ3_XXS)"),
            (26, "file_type 26 (llama.cpp's IQ3_S)"),
            (29, "file_type 29 (llama.cpp's IQ2_M)"),
            (30, "IQ4_XS"),
            (31, "IQ1_M"),
            (33, "file_type 33"),
            (36, "TQ1_0"),
            (37, "TQ2_0"),
            (38, "MXFP4_MOE"),
            (40, "Q1_0"),
            (41, "Q2_0"),
            (42, "F8_E4M3"),
            (43, "file_type 43"),
        ] {
            assert_eq!(file_type_word(v), want);
        }
    }

    /// A model that notes when it is dropped.
    struct Witness(Arc<AtomicBool>);

    impl Drop for Witness {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// The worker's model is never dropped on its thread: not when a decision panics, whose
    /// request is answered by its reply's end, nor when the server drops its sender.
    #[test]
    fn the_worker_leaves_its_model_to_the_process_exit() {
        for body in ["panic", "answered"] {
            let dropped = Arc::new(AtomicBool::new(false));
            let model = Witness(Arc::clone(&dropped));
            let (jobs, rx) = mpsc::channel::<Job>();
            let worker = std::thread::spawn(move || {
                answer_jobs(model, &rx, |_, body| {
                    assert_ne!(body, "panic", "the test's panic in a decision");
                    Err(DecideError::Engine(body.to_owned()))
                });
            });
            let (reply, answer) = mpsc::channel();
            jobs.send((body.to_owned(), reply))
                .expect("the worker takes a job");
            let answered = answer
                .recv()
                .map(|a| a.map(|_| ()).map_err(|e| e.to_string()));
            drop(jobs);
            let ended = worker.join();
            assert_eq!(
                (answered, ended.is_err()),
                if body == "panic" {
                    (Err(mpsc::RecvError), true)
                } else {
                    (Ok(Err("answered".to_owned())), false)
                },
                "{body}: (the answer, whether the worker panicked)"
            );
            assert!(
                !dropped.load(Ordering::SeqCst),
                "{body}: the worker dropped its model"
            );
        }
    }
}
