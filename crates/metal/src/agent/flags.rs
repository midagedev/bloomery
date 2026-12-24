//! The command line of `bloomery-serve-metal`: the agent contract's flags (`--recommend`,
//! `--dry-run`, `--json`, `--help`, `--version`, `--model NAME[:VARIANT]`), taken out first
//! ([`take_agent`]), and the server's own ([`parse`]), which a model file or repo, an address, a
//! context, a template, an alias, keys and a draft make up. A flag the server cannot honour, among
//! them the CUDA server's placement flags, is refused by name with the status 64.
//!
//! Image input is llama-server's spelling ([`ImageFlags`]): `--mmproj FILE` takes images with
//! that encoder file, `--no-mmproj` takes none, and `--image-min-tokens N` / `--image-max-tokens
//! N` bound the merged tokens an image takes ([`ImageBounds`]), over 8 and
//! [`IMAGE_MAX_DEFAULT`] for an `--mmproj` file and over the default of the tower a start finds
//! when it is given no file (an Inkling 2 tower: 1 and 1,024). A maximum past [`IMAGE_MAX_CAP`],
//! a minimum above the maximum, bounds beside `--no-mmproj` and `--mmproj` beside `--no-mmproj`
//! are refused by name at the parse; bounds that reach a start with no tower to bound are
//! refused at the start ([`ImageBounds::unused`], and the fit check for a family that takes no
//! image).

use std::path::{Path, PathBuf};

use hf::source::Source;
use runtime::width::Mode as WidthMode;
use serve::cachepolicy::{CachePolicy, Has, Owns};
use serve::exit::Code;
use serve::flag::{self, ApiKeys};
use serve::vocab::TemplateFile;
use vision::arch::qwen3vl::TokenLimits;

use super::NAME;
use super::refuse::Refusal;
use crate::model_arg;

/// What the usage line says; `--help` prints it on stdout.
pub const USAGE: &str = "\
usage: bloomery-serve-metal [--model NAME[:VARIANT] | -m PATH | --model-file PATH | --hf REPO[@REV][:QUANT]]
                            [--recommend] [--dry-run] [--json] [--host H] [--port P] [--ctx C]
                            [--chat-template-file PATH] [--alias NAME] [--queue-depth Q]
                            [--api-key KEY] [--api-key-file F]
                            [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE]
                            [--output-lang-gloss on|off] [--checkpoint-budget SIZE] [--cache-ttl SECONDS]
                            [--cache-ram MIB] [--slot-save-path DIR] [--no-keep-cache] [--parallel N]
                            [--draft lookup | --draft mtp [--mtp SIDECAR]]
                            [--mmproj FILE | --no-mmproj] [--image-min-tokens N] [--image-max-tokens N]
                            | --support [--json] | --version
  --model NAME[:VARIANT]    a model this server starts by name (the rows of docs/mac.md); the best row that
                            fits this Mac's memory, or the named one
  --recommend [--json]      what this Mac serves, with the reason a row is rejected, then stop
  --dry-run [--json]        the pick of --model NAME and what a start would run, downloads nothing, then stop;
                            exits as the start would: 82 (disk-short) for a pick the models volume cannot
                            take, printed with no `start`, and the refusal's code when nothing fits
  --support [--json]        what each model family attaches on each backend (docs/support.tsv), no model read
  -m PATH                   a GGUF file (its first shard) or a checkpoint folder; --hf REPO is fetched into the cache
  --draft lookup            serves the n-gram lookup draft (no sidecar), two rows a pass
  --draft mtp [--mtp SIDECAR] serves the MTP draft layer (in-file for Qwen4, explicit sidecar, or unambiguous sibling)
  --mmproj FILE             takes images with the encoder file (a qwen3vl_merger projector for a Qwen4 model, an
                            inkling2v one for Inkling 2); omitting both --mmproj and --no-mmproj auto-discovers an
                            unambiguous sibling projector, else an Inkling 2 MLX folder's own tower; --no-mmproj
                            takes none; --image-min-tokens and --image-max-tokens bound an image's tokens, the
                            encoder file's and a discovered tower's (unset: 8 and 1024, but 1 and 1024 for an Inkling 2
                            tower found with no --mmproj; at most 4096)
  --ctx (--ctx-size, -c) defaults to the smaller of 32768 and the file's context_length,
  cut to the largest that fits the device's free bytes (the --parallel slots' parked states among them)
  --checkpoint-budget SIZE  host bytes one sequence's checkpoints may hold, 512M, 4G or a byte count; default 4G
  --parallel (-np) N        N slots (default 1): each slot is one request's conversation, and they take
                            the one session in turns of 64 tokens, the slot the session leaves parked on
                            the host as a saved state. No slot makes another faster: one session runs one
                            request at a time, so what N buys is that a second request starts while the
                            first is running, not more tokens a second. The parked states take N x one
                            saved sequence at --ctx
                            rows (the start line says the bytes) out of the room the load leaves, before
                            the prompt cache. With --ctx unset the rows are cut until the load and the N
                            states fit (a line names the cut); an N the room cannot hold at an asked --ctx
                            is refused naming the most slots and the most --ctx rows that fit. A draft
                            keeps drafting; every slot has the whole --ctx
  --place and -ngl are refused: the model sits in this Mac's unified memory, one session on one device
  --cache-ram MIB           host RAM, in MiB, the prompt cache may hold saved sequences in (every family
                            whose session keeps a byte form of its sequence: all of them today); a request
                            that shares a saved sequence restores it instead of prompting it again; 0 turns
                            it off; unset, the least of 8 GiB, an eighth of this Mac's memory and half of
                            what the room leaves after the load (the start line says which bound set it;
                            beside --draft too: a saved sequence carries the draft's side). A saved sequence
                            is held whole: a request restores all of it or none of it
  --slot-save-path DIR      the directory POST /cache/save and /cache/load and the slot actions keep files in
                            (it must exist; every family whose session keeps a byte form of its sequence)
  --no-keep-cache           with --slot-save-path, do not write the cache to its restart file at the stop and
                            do not read it back at the start (default: kept)
  --cache-ttl SECONDS       drop a cached sequence and the one the idle slot holds after SECONDS without a
                            request; the next request prefills again; 0, the default, keeps them until room
                            is needed or another request replaces them
  --kv-floor and --kv-giveback are refused: every weight is resident, so no K/V floor and no expert is
  demoted for one to give back";

/// The first line of a bare start and of `--help`: what an agent runs to learn what this Mac
/// serves, and how it starts one.
pub const LEAD: &str = "bloomery-serve-metal: run `bloomery-serve-metal --recommend --json` to see what this \
Mac can serve, then `bloomery-serve-metal --model NAME` to start it (docs/agents.md)";

/// The model's path flags; `--hf` is the repo's and `--model` a catalog name.
const PATH_FLAGS: &[&str] = &["-m", "--model-file"];

/// The CUDA server's flags this server cannot honour, each with the reason it is refused.
const REFUSED: &[(&[&str], &str)] = &[
    (
        &["--place"],
        "this server has no placement: the model sits in this Mac's unified memory",
    ),
    (
        &["-ngl", "--n-gpu-layers", "--gpu-layers"],
        "this server runs every layer on this Mac's GPU",
    ),
];

/// The flags that take a value, so that a value is never read as a flag.
const VALUE_FLAGS: &[&str] = &[
    "--model",
    "-m",
    "--model-file",
    "--hf",
    "--host",
    "--port",
    "--ctx",
    "--ctx-size",
    "-c",
    TemplateFile::FLAG,
    "--alias",
    "--queue-depth",
    "--api-key",
    "--api-key-file",
    "--output-lang",
    "--output-lang-bias",
    "--output-lang-scope",
    "--output-lang-gloss",
    "--cache-ram",
    "--slot-save-path",
    "--cache-ttl",
    "--kv-floor",
    "--kv-giveback",
    "--checkpoint-budget",
    "--parallel",
    "-np",
    "--draft",
    "--mtp",
    "--mmproj",
    "--image-min-tokens",
    "--image-max-tokens",
];

/// What this server attaches of the owners the cache flags stand on (docs/support.tsv, the Metal
/// rows): the checkpoints of every family it serves, the prompt cache of the families whose
/// session keeps a byte form of its sequence (a start of another family refuses `--cache-ram`
/// by name), and no K/V floor (so no give-back), since one pool of unified memory holds every
/// weight.
const OWNS: Owns = Owns {
    prompt_cache: Has::Yes,
    ctx_floor: Has::Na,
    kv_giveback: Has::Na,
    checkpoint: Has::Yes,
};

/// What a family whose session keeps no byte form of its sequence attaches of the same owners:
/// [`OWNS`] without the prompt cache, so its start refuses `--cache-ram` in the support table's
/// words (docs/support.tsv: prompt_cache missing).
const OWNS_NO_BYTE_FORM: Owns = Owns {
    prompt_cache: Has::Missing,
    ..OWNS
};

/// The cache flags `cache` held against the family a start opened (`family`): `--cache-ram` is
/// refused by name, in the support table's words, where the family's session keeps no byte form of
/// its sequence ([`crate::arch::Takes::cache`] false). `parse` takes the flag for the families that
/// keep one (every row today), so only the start knows the file's family. The start's fit
/// check refuses it first, before anything is fetched ([`crate::agent::fit::of_path`]); this holds
/// the open itself for a file that reaches it another way.
///
/// # Errors
/// The refusal, in the usage class.
pub fn hold_cache(family: &str, cache: &CachePolicy) -> Result<(), Refusal> {
    hold_cache_of(family, crate::arch::takes(Some(family)), cache)
}

/// [`hold_cache`] for a family that takes what `takes` says: no row of [`crate::arch`] keeps no
/// byte form today, so a test hands it a [`crate::arch::Takes`] of its own.
fn hold_cache_of(
    family: &str,
    takes: crate::arch::Takes,
    cache: &CachePolicy,
) -> Result<(), Refusal> {
    let owns = if takes.cache { OWNS } else { OWNS_NO_BYTE_FORM };
    cache.refuse(family, owns).map_err(usage)
}

/// The cache flags a start was given that a family keeping no byte form of its sequence refuses,
/// as the words the fit check names them in: `--cache-ram`, `--slot-save-path`, or both.
#[must_use]
pub fn cache_asked(a: &Args) -> Option<&'static str> {
    match (a.cache.ram.is_some(), a.slot_save_path.is_some()) {
        (false, false) => None,
        (true, false) => Some("--cache-ram"),
        (false, true) => Some("--slot-save-path"),
        (true, true) => Some("--cache-ram and --slot-save-path"),
    }
}

/// The merged tokens an image takes at most when no flag says: a quarter of mtmd's 4,096, so
/// the tower's activations (sized for the maximum) stay near 0.2 GB [derived].
pub const IMAGE_MAX_DEFAULT: usize = 1024;

/// The merged tokens an image takes at least when no flag says: mtmd's.
pub const IMAGE_MIN_DEFAULT: usize = 8;

/// The largest `--image-max-tokens` this server takes: mtmd's own maximum for the projector.
pub const IMAGE_MAX_CAP: usize = 4096;

/// `--image-min-tokens` and `--image-max-tokens` as given, each unset until a flag says: the
/// bounds of an image's merged tokens, kept whichever tower a start opens (the `--mmproj` file's,
/// a sibling file's, the model folder's own) and resolved over that tower's default
/// ([`ImageBounds::over`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageBounds {
    pub min: Option<usize>,
    pub max: Option<usize>,
}

impl ImageBounds {
    /// Whether either flag was given.
    #[must_use]
    pub fn is_set(&self) -> bool {
        self.min.is_some() || self.max.is_some()
    }

    /// The flags given, as the words a refusal names them in.
    #[must_use]
    pub fn named(&self) -> Option<&'static str> {
        match (self.min.is_some(), self.max.is_some()) {
            (false, false) => None,
            (true, false) => Some("--image-min-tokens"),
            (false, true) => Some("--image-max-tokens"),
            (true, true) => Some("--image-min-tokens and --image-max-tokens"),
        }
    }

    /// What the flags say alone, with no tower's default to read them against: a maximum past
    /// [`IMAGE_MAX_CAP`], a count of 0 and a minimum above the maximum, each refused by name.
    pub fn check(&self) -> Result<(), String> {
        if let Some(max) = self.max
            && max > IMAGE_MAX_CAP
        {
            return Err(format!(
                "--image-max-tokens {max}: past this server's cap of {IMAGE_MAX_CAP} tokens an image \
                 (mtmd's maximum for the projector)"
            ));
        }
        let min = self.min.unwrap_or(1);
        TokenLimits::new(min, self.max.unwrap_or(min.max(1)))
            .map(|_| ())
            .map_err(|e| format!("--image-min-tokens/--image-max-tokens: {e}"))
    }

    /// The limits a tower opens at: the flags given over `default`, the tower's own. A flag that
    /// leaves the pair out of order against the default (a maximum under the default's minimum) is
    /// refused by name.
    pub fn over(&self, default: TokenLimits) -> Result<TokenLimits, String> {
        self.check()?;
        TokenLimits::new(
            self.min.unwrap_or(default.min()),
            self.max.unwrap_or(default.max()),
        )
        .map_err(|e| format!("--image-min-tokens/--image-max-tokens: {e}"))
    }

    /// The refusal of bounds that no tower of this start takes: they bound an image's tokens, and
    /// the start opens no image input (no `--mmproj`, no sibling projector, no tower in the model
    /// folder). `Ok` when no flag was given.
    pub fn unused(&self) -> Result<(), Refusal> {
        match self.named() {
            None => Ok(()),
            Some(flags) => Err(usage(format!(
                "{flags}: this start opens no image tower to bound (no --mmproj, no sibling \
                 projector, no tower in the model folder)"
            ))),
        }
    }
}

/// The image-input flags as given.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageFlags {
    /// `--mmproj FILE`.
    pub mmproj: Option<PathBuf>,
    /// `--no-mmproj`.
    pub no_mmproj: bool,
    /// `--image-min-tokens N`.
    pub min_tokens: Option<usize>,
    /// `--image-max-tokens N`.
    pub max_tokens: Option<usize>,
}

/// The image input a start serves: the encoder file and an image's merged-token limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInput {
    pub mmproj: PathBuf,
    pub limits: TokenLimits,
}

impl ImageFlags {
    /// The token bounds the flags give.
    #[must_use]
    pub fn bounds(&self) -> ImageBounds {
        ImageBounds {
            min: self.min_tokens,
            max: self.max_tokens,
        }
    }

    /// The image input the flags ask for, `None` for none. Refused by name: `--mmproj` beside
    /// `--no-mmproj`, bounds beside `--no-mmproj`, a maximum past [`IMAGE_MAX_CAP`], a minimum
    /// of 0 or above the maximum. Bounds with no `--mmproj` are no refusal here: they bound the
    /// tower a start finds ([`ImageBounds::over`]), and a start that finds none refuses them
    /// ([`ImageBounds::unused`]).
    pub fn input(&self) -> Result<Option<ImageInput>, String> {
        let bounds = self.bounds();
        bounds.check()?;
        match (&self.mmproj, self.no_mmproj) {
            (Some(p), true) => Err(format!(
                "--mmproj {} with --no-mmproj: the two flags contradict; give one",
                p.display()
            )),
            (None, true) if bounds.is_set() => Err(
                "--image-min-tokens/--image-max-tokens with --no-mmproj: no image input to bound"
                    .to_owned(),
            ),
            (None, _) => Ok(None),
            (Some(p), false) => Ok(Some(ImageInput {
                mmproj: p.clone(),
                limits: bounds.over(
                    TokenLimits::new(IMAGE_MIN_DEFAULT, IMAGE_MAX_DEFAULT)
                        .expect("the default limits are ordered"),
                )?,
            })),
        }
    }
}

/// The flags of the agent contract, taken out before the server's own are parsed.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Agent {
    /// `--json`: the result as one JSON document on stdout.
    pub json: bool,
    /// `--dry-run`: the pick of a start by name, then stop before any download.
    pub dry_run: bool,
    /// `--recommend`: the pick for every model, then stop.
    pub recommend: bool,
    /// `--help` or `-h`.
    pub help: bool,
    /// `--version`.
    pub version: bool,
    /// `--support`: the support table (`bloomery_placement::support`), then stop.
    pub support: bool,
    /// `--model V`: a catalog model's name, as given.
    pub model: Option<String>,
}

/// `args` with the agent contract's flags taken out, and what they said. `--model` with no value,
/// or given twice, is refused by name.
pub fn take_agent(args: &[String]) -> Result<(Agent, Vec<String>), Refusal> {
    let mut agent = Agent::default();
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => agent.json = true,
            "--dry-run" => agent.dry_run = true,
            "--recommend" => agent.recommend = true,
            "--help" | "-h" => agent.help = true,
            "--version" => agent.version = true,
            "--support" => agent.support = true,
            "--model" => {
                let value = it.next().ok_or_else(|| {
                    Refusal::new(
                        Code::Usage,
                        "--model needs a value: a model's name, as --recommend --json lists them",
                    )
                    .offering(&["--recommend", "--json"])
                })?;
                if let Some(first) = &agent.model {
                    return Err(Refusal::new(
                        Code::Usage,
                        format!("the model is named twice: --model {first} and --model {value}"),
                    ));
                }
                agent.model = Some(value.clone());
            }
            flag if VALUE_FLAGS.contains(&flag) || refused(flag).is_some() => {
                rest.push(a.clone());
                rest.extend(it.next().cloned());
            }
            _ => rest.push(a.clone()),
        }
    }
    Ok((agent, rest))
}

/// Why this server refuses `flag`, when it is one it knows it cannot honour.
fn refused(flag: &str) -> Option<&'static str> {
    REFUSED
        .iter()
        .find(|(flags, _)| flags.contains(&flag))
        .map(|(_, why)| *why)
}

/// The draft the server runs beside the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draft {
    /// `--draft mtp --mtp SIDECAR`: the sidecar's draft layer.
    Mtp,
    /// `--draft lookup`: the context's n-grams.
    Lookup,
}

/// The server's own flags.
#[derive(Debug)]
pub struct Args {
    /// `-m`, `--model-file` or `--hf`; `None` when the command line names none, which a start by
    /// name fills with its pick.
    pub model: Option<Source>,
    pub host: String,
    pub port: u16,
    pub ctx: Option<usize>,
    pub template_file: TemplateFile,
    pub alias: Option<String>,
    pub queue_depth: Option<usize>,
    pub api_keys: ApiKeys,
    /// `--output-lang`, `--output-lang-bias`, `--output-lang-scope`, `--output-lang-gloss`: default
    /// script filter.
    pub script_filter: Option<serve::script::ScriptFilter>,
    /// `--checkpoint-budget`, `--cache-ttl` and the other cache flags, which
    /// [`CachePolicy::refuse`] held against what this server attaches: only the checkpoint budget
    /// and the cache time to live are ever set.
    pub cache: CachePolicy,
    /// `--slot-save-path`: the directory the cache files and slot files go to; `None` keeps none.
    pub slot_save_path: Option<PathBuf>,
    /// `--parallel` (`-np`): the slots that take the session in turns, as given; `None` without
    /// the flag ([`Args::slot_count`]).
    pub parallel: Option<usize>,
    /// `--draft`: which draft the server runs beside the session.
    pub draft: Option<Draft>,
    /// `--mtp`: the sidecar of `--draft mtp`.
    pub mtp: Option<PathBuf>,
    /// `BLOOMERY_MTP_WIDTH`: how many of a proposal's ids a pass verifies.
    pub width: WidthMode,
    /// `BLOOMERY_METAL_MX8`: the layout an Inkling 2 file's MXFP8 coda stacks load in; `None`
    /// unset (the quads).
    pub mx8: Option<&'static str>,
    /// `--mmproj` and its limits: the image input the server takes; `None` takes none.
    pub image: Option<ImageInput>,
    /// `--no-mmproj`: no image input, neither a discovered sibling `mmproj` nor an Inkling 2 MLX
    /// folder's own tower.
    pub no_mmproj: bool,
    /// `--image-min-tokens` and `--image-max-tokens`, as given: they bound the tower of `--mmproj`
    /// and a tower the start finds, so they are kept here, not only in `image`.
    pub image_bounds: ImageBounds,
}

impl Args {
    /// `--slot-save-path` on a family whose session keeps no byte form of its sequence
    /// ([`crate::arch::Takes::cache`] false, `family`), refused by name at its start: the files hold
    /// that byte form. `parse` takes the flag for the families that keep it (every row today), so
    /// only the start knows the file's family. The start's fit check refuses it first, before
    /// anything is fetched ([`crate::agent::fit::of_path`]).
    ///
    /// # Errors
    /// The refusal, in the usage class.
    pub fn refuse_slot_files(&self, family: &str) -> Result<(), Refusal> {
        self.refuse_slot_files_of(family, crate::arch::takes(Some(family)))
    }

    /// [`Args::refuse_slot_files`] for a family that takes what `takes` says (a test's own: no
    /// row keeps no byte form today).
    fn refuse_slot_files_of(&self, family: &str, takes: crate::arch::Takes) -> Result<(), Refusal> {
        if self.slot_save_path.is_some() && !takes.cache {
            return Err(usage(format!(
                "--slot-save-path: the {family} seat runs no slot_file (docs/support.tsv: slot_file \
                 missing)"
            )));
        }
        Ok(())
    }

    /// The slots a start serves: the `--parallel` count, one without the flag.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.parallel.unwrap_or(1)
    }

    /// The server's slots: the `--parallel` count, which the start gives the session in turns
    /// (`serve::SwapEngine`, one when the flag is not given: the session is one sequence); the
    /// queue depth `--queue-depth` gave, and the cache time to live `--cache-ttl` gave
    /// ([`CachePolicy::ttl`]), which drops the sequence a slot holds, and the prompt cache's
    /// states ([`Args::cache`]), when they have idled that long. The one place the three
    /// `bloomery-serve-metal` starts read the options from.
    #[must_use]
    pub fn slots(&self) -> serve::SlotConfig {
        serve::SlotConfig {
            parallel: self.slot_count(),
            queue_depth: self.queue_depth,
            cache_ttl: self.cache.ttl(),
            ..serve::SlotConfig::default()
        }
    }
}

fn usage(message: impl Into<String>) -> Refusal {
    Refusal::new(Code::Usage, message)
}

/// A `BLOOMERY_*` value the server refuses: the class of a lever, not of a flag.
fn lever(message: impl Into<String>) -> Refusal {
    Refusal::new(Code::Lever, message)
}

/// The server's flags in `args` (the agent contract's are out), with `width` the value of
/// `BLOOMERY_MTP_WIDTH`. A flag or a value the server refuses is a usage refusal naming it.
pub fn parse(width: Option<&str>, args: &[String]) -> Result<Args, Refusal> {
    let mut model = Vec::new();
    let mut a = Args {
        model: None,
        host: "127.0.0.1".to_owned(),
        port: 8080,
        ctx: None,
        template_file: TemplateFile::default(),
        alias: None,
        queue_depth: None,
        api_keys: ApiKeys::default(),
        script_filter: None,
        cache: CachePolicy::default(),
        slot_save_path: None,
        parallel: None,
        draft: None,
        mtp: None,
        width: WidthMode::Cost,
        mx8: None,
        image: None,
        no_mmproj: false,
        image_bounds: ImageBounds::default(),
    };
    let mut image = ImageFlags::default();
    let mut script = flag::ScriptFlags::default();
    let mut it = args.iter();
    while let Some(f) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| usage(format!("{f} needs a value")))
        };
        match f.as_str() {
            "-m" | "--model-file" | "--hf" => model.push((f.clone(), val()?)),
            "--host" => a.host = val()?,
            "--port" => a.port = flag::number(f, &val()?).map_err(usage)?,
            c if flag::CTX.contains(&c) => a.ctx = Some(flag::number(f, &val()?).map_err(usage)?),
            TemplateFile::FLAG => a.template_file.set(&val()?),
            "--alias" => a.alias = Some(val()?),
            "--queue-depth" => a.queue_depth = Some(flag::number(f, &val()?).map_err(usage)?),
            k if flag::KEYS.contains(&k) => a.api_keys.add(f, &val()?).map_err(usage)?,
            s if flag::SCRIPT.contains(&s) => script.add(f, &val()?).map_err(usage)?,
            c if flag::CACHE.contains(&c) => a.cache.add(f, &val()?).map_err(usage)?,
            "--slot-save-path" => a.slot_save_path = Some(val()?.into()),
            flag::NO_KEEP_CACHE => {
                a.cache.take_keep(f);
            }
            "--parallel" | "-np" => {
                a.parallel = match flag::number(f, &val()?).map_err(usage)? {
                    0 => return Err(usage(format!("{f} 0: at least one slot"))),
                    slots => Some(slots),
                };
            }
            "--draft" => match val()?.as_str() {
                "mtp" => a.draft = Some(Draft::Mtp),
                "lookup" => a.draft = Some(Draft::Lookup),
                other => return Err(usage(format!("--draft {other}: lookup or mtp"))),
            },
            "--mtp" => a.mtp = Some(val()?.into()),
            "--mmproj" => image.mmproj = Some(val()?.into()),
            "--no-mmproj" => image.no_mmproj = true,
            "--image-min-tokens" => {
                image.min_tokens = Some(flag::number(f, &val()?).map_err(usage)?);
            }
            "--image-max-tokens" => {
                image.max_tokens = Some(flag::number(f, &val()?).map_err(usage)?);
            }
            other => {
                return Err(match refused(other) {
                    Some(why) => usage(format!("{other}: {why}")),
                    None => usage(format!("unknown flag {other}")),
                });
            }
        }
    }
    a.image = image.input().map_err(usage)?;
    a.no_mmproj = image.no_mmproj;
    a.image_bounds = image.bounds();
    a.script_filter = script.finish().map_err(usage)?;
    a.cache.refuse(NAME, OWNS).map_err(usage)?;
    a.cache
        .hold_keep(a.slot_save_path.is_some())
        .map_err(usage)?;
    if !model.is_empty() {
        a.model = Some(
            model_arg::named(&model, PATH_FLAGS, None, "-m PATH or --hf REPO").map_err(usage)?,
        );
    }
    match (a.draft, &a.mtp) {
        (None, Some(_)) => {
            return Err(usage(
                "--mtp: the server drafts with the sidecar only under --draft mtp",
            ));
        }
        (Some(Draft::Lookup), Some(_)) => {
            return Err(usage(
                "--draft lookup: the lookup has no sidecar; --mtp goes with --draft mtp",
            ));
        }
        _ => {}
    }
    if let Some(w) = width
        && a.draft.is_none()
    {
        return Err(lever(format!(
            "{}={w}: it picks the width a drafted window verifies; give --draft lookup or mtp",
            bloomery_levers::MTP_WIDTH
        )));
    }
    a.width = WidthMode::of(width)
        .map_err(|_| lever(format!("{}: cost or fixed", bloomery_levers::MTP_WIDTH)))?;
    Ok(a)
}

/// The files the flags name, which a start reads whatever model it runs: the template, the MTP
/// sidecar, the image encoder file and the slot save directory. A file that is not there is
/// `no-model`, and a directory that is not one a usage refusal, said before anything is picked or
/// fetched, so that a dry run and a start end alike. The same pre-flight fixes the checkpoint budget
/// `--checkpoint-budget` names ([`CachePolicy::apply_budget`]), which the first price of the start
/// would otherwise read from the environment.
///
/// # Errors
/// The first flag whose file cannot be read, as `no-model`; a `--slot-save-path` that is no
/// directory, or a budget the process fixed at another figure already, as a usage refusal.
pub fn check_files(a: &Args) -> Result<(), Refusal> {
    a.cache.apply_budget().map_err(usage)?;
    a.template_file
        .check()
        .map_err(|e| Refusal::new(Code::NoModel, e))?;
    if let Some(path) = &a.mtp
        && !path.exists()
    {
        return Err(Refusal::new(
            Code::NoModel,
            format!("--mtp {}: no such file or folder", path.display()),
        ));
    }
    if let Some(image) = &a.image
        && !Path::new(&image.mmproj).is_file()
    {
        return Err(Refusal::new(
            Code::NoModel,
            format!("--mmproj {}: no such file", image.mmproj.display()),
        ));
    }
    // A flag value that is no directory is the flag's refusal (64), as it was when the server
    // bound its slot save directory: a typo here costs no fetch and no load.
    if let Some(dir) = &a.slot_save_path
        && !dir.is_dir()
    {
        return Err(usage(format!(
            "--slot-save-path {}: no such directory",
            dir.display()
        )));
    }
    Ok(())
}

/// The refusal of a start that names no model.
#[must_use]
pub fn no_model() -> Refusal {
    Refusal::new(
        Code::NoModel,
        format!(
            "no model named: give --model NAME, -m PATH or --hf REPO; the models {NAME} starts by \
             name: {}",
            super::pick::models()
                .iter()
                .map(|m| m.name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    )
    .offering(&["--recommend", "--json"])
}

/// What a bare start and `--help` print after the lead and the usage: one line a model, with its
/// variants.
#[must_use]
pub fn models_text() -> String {
    let mut out = String::from(
        "models (--model NAME[:VARIANT]; the first verified variant that fits is the pick)",
    );
    for model in super::pick::models() {
        let variants: Vec<&str> = model.rows.iter().map(|r| r.variant).collect();
        out.push_str(&format!("\n  {}  [{}]", model.name, variants.join(", ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    fn parsed(s: &str) -> Result<Args, Refusal> {
        parse(None, &line(s))
    }

    /// The agent flags come out of the command line wherever they stand and the rest keeps its
    /// order; a value that looks like a flag stays a value. Mutant: a scan that reads `--alias
    /// --json` as the flag.
    #[test]
    fn the_agent_flags_come_out_of_the_arguments() {
        let (agent, rest) = take_agent(&line(
            "--port 0 --model qwen3:Q4_K_M --json --dry-run --alias --recommend --ctx 4096",
        ))
        .expect("taken");
        assert_eq!(
            agent,
            Agent {
                json: true,
                dry_run: true,
                recommend: false,
                help: false,
                version: false,
                support: false,
                model: Some("qwen3:Q4_K_M".to_owned()),
            }
        );
        assert_eq!(rest, line("--port 0 --alias --recommend --ctx 4096"));
        let (agent, rest) = take_agent(&line("-h --version --support")).expect("taken");
        assert!(agent.help && agent.version && agent.support && rest.is_empty());
    }

    /// The flags of `flag::SCRIPT` take a value, so the agent scan never reads that value as an
    /// agent flag: `--output-lang-gloss --json` is the gloss flag with the value `--json`.
    ///
    /// FAIL-first (mutant: `--output-lang-gloss` out of `VALUE_FLAGS`): `--json` was read as the
    /// agent flag.
    #[test]
    fn a_script_flag_takes_its_value_before_the_agent_flags_do() {
        for flag in serve::flag::SCRIPT {
            let (agent, rest) =
                take_agent(&line(&format!("{flag} --json --dry-run"))).expect("taken");
            assert!(!agent.json, "{flag}: --json is its value");
            assert!(agent.dry_run);
            assert_eq!(rest, line(&format!("{flag} --json")), "{flag}");
        }
    }

    /// `--model` with no value, or twice, is a usage refusal naming it.
    #[test]
    fn a_model_flag_without_a_value_or_twice_is_refused() {
        let e = take_agent(&line("--model")).unwrap_err();
        assert_eq!(e.code, Code::Usage);
        assert!(
            e.message.starts_with("--model needs a value"),
            "{}",
            e.message
        );
        let e = take_agent(&line("--model a --model b")).unwrap_err();
        assert!(e.message.contains("named twice"), "{}", e.message);
    }

    /// The CUDA server's placement flags are refused by name with their reason, whatever follows
    /// them, and so is any flag the server does not know; each is a usage refusal. Mutant: a
    /// parser that skips `-np` and its value.
    #[test]
    fn the_flags_this_server_cannot_honour_are_refused_by_name() {
        for (flags, why) in [
            ("--place a", "unified memory"),
            ("-ngl 99", "every layer"),
            ("--n-gpu-layers 99", "every layer"),
        ] {
            let e = parsed(&format!("--hf o/r {flags}")).unwrap_err();
            assert_eq!(e.code, Code::Usage, "{flags}");
            let flag = flags.split_whitespace().next().expect("a flag");
            assert!(e.message.starts_with(&format!("{flag}: ")), "{}", e.message);
            assert!(e.message.contains(why), "{}", e.message);
        }
        let e = parsed("--hf o/r --embd-model x").unwrap_err();
        assert_eq!(e.message, "unknown flag --embd-model");
    }

    /// `--parallel N` and `-np N` ask N slots that take the session in turns: the count reaches the
    /// server's slot config, the last of two flags wins, and no flag is one slot, as before the
    /// flag. A count of 0, a value that is no number and a flag with no value are refused by name
    /// in the usage class. Mutants: `--parallel` left in the refused list; `slots` reading a
    /// constant; a count of 0 taken.
    #[test]
    fn parallel_asks_slots_in_turns_and_refuses_what_is_no_count_of_slots() {
        for (flags, want) in [
            ("--port 0", 1),
            ("--parallel 1", 1),
            ("--parallel 2", 2),
            ("-np 3", 3),
            ("--parallel 2 -np 4", 4),
        ] {
            let slots = parsed(&format!("--hf o/r {flags}")).expect(flags).slots();
            assert_eq!(slots.parallel, want, "{flags}");
        }
        for (flags, why) in [
            ("--parallel 0", "at least one slot"),
            ("-np 0", "at least one slot"),
            ("--parallel x", "invalid digit"),
            ("-np -1", "invalid digit"),
            ("--parallel", "needs a value"),
        ] {
            let e = parsed(&format!("--hf o/r {flags}")).unwrap_err();
            assert_eq!(e.code, Code::Usage, "{flags}");
            let flag = flags.split_whitespace().next().expect("a flag");
            assert!(e.message.starts_with(flag), "{flags}: {}", e.message);
            assert!(e.message.contains(why), "{flags}: {}", e.message);
        }
        // The agent scan takes the count as the flag's value, wherever the flag stands.
        let (_, rest) = take_agent(&line("--parallel 2 --json -np 3")).expect("taken");
        assert_eq!(rest, line("--parallel 2 -np 3"));
    }

    /// The cache flags are `serve::cachepolicy`'s: `--checkpoint-budget` and `--cache-ram` are taken
    /// (the server prices every family's checkpoints; every family's session keeps a prompt cache),
    /// the two others the server has no owner for are refused by name in the table's words, each flag takes a value past
    /// the agent scan, and a start with none is the default policy. Mutants: a flag out of
    /// `VALUE_FLAGS` (its value read as an agent flag), the budget not carried, a refusal skipped.
    #[test]
    fn the_cache_flags_are_the_one_owners() {
        assert!(parsed("--port 0").unwrap().cache.is_default());
        let a = parsed("--hf o/r --checkpoint-budget 2G").unwrap();
        assert_eq!(a.cache.checkpoint_budget(), Some(2 << 30));
        for flag in serve::flag::CACHE {
            let (agent, rest) =
                take_agent(&line(&format!("{flag} --json --dry-run"))).expect("taken");
            assert!(!agent.json, "{flag}: --json is its value");
            assert_eq!(rest, line(&format!("{flag} --json")), "{flag}");
        }
        for (flags, said) in [
            (
                "--kv-floor 8192",
                "--kv-floor: the bloomery-serve-metal seat runs no ctx_floor (docs/support.tsv: ctx_floor na)",
            ),
            (
                "--kv-giveback reset",
                "--kv-giveback: the bloomery-serve-metal seat runs no giveback (docs/support.tsv: giveback na)",
            ),
        ] {
            let e = parsed(&format!("--hf o/r {flags}")).unwrap_err();
            assert_eq!(e.code, Code::Usage, "{flags}");
            assert_eq!(e.message, said, "{flags}");
        }
        // The prompt cache is the session's that keeps a byte form of its sequence (every row's
        // today): `parse` takes `--cache-ram` and `--slot-save-path`, and the start of a family
        // with no byte form of its sequence refuses them in the table's words. No row keeps none,
        // so the refusal is held on a family of the test's own (`no_form`, a `Takes` with the
        // cache off). Mutants: `OWNS` with the prompt cache missing again, a start that never
        // asks, `takes.cache` read the wrong way.
        let a = parsed("--hf o/r --cache-ram 256 --slot-save-path /d").unwrap();
        assert_eq!(a.cache.ram, Some(256 << 20), "MiB to bytes");
        assert_eq!(a.slot_save_path, Some(PathBuf::from("/d")));
        let no_form = crate::arch::Takes {
            cache: false,
            ..crate::arch::DEFAULT
        };
        assert_eq!(
            hold_cache_of("fake", no_form, &a.cache)
                .unwrap_err()
                .message,
            "--cache-ram: the fake seat runs no prompt_cache (docs/support.tsv: prompt_cache missing)"
        );
        assert_eq!(
            a.refuse_slot_files_of("fake", no_form).unwrap_err().message,
            "--slot-save-path: the fake seat runs no slot_file (docs/support.tsv: slot_file missing)"
        );
        let none = parsed("--hf o/r").unwrap();
        assert!(hold_cache_of("fake", no_form, &none.cache).is_ok());
        assert!(none.refuse_slot_files_of("fake", no_form).is_ok());
        // Every row keeps a byte form and takes both flags by its arch string; an arch no row names
        // is the default session's, which keeps one too.
        for family in [
            "inkling2",
            "qwen4exp",
            "qwen35moe",
            "qwen3moe",
            "lfm3",
            "llama",
            "another-unregistered",
        ] {
            assert!(hold_cache(family, &a.cache).is_ok(), "{family}");
            assert!(a.refuse_slot_files(family).is_ok(), "{family}");
        }
        assert!(
            crate::arch::FAMILIES.iter().all(|f| f.cache) && crate::arch::DEFAULT.cache,
            "no row is without a byte form: the refusals above are held on the test's own family"
        );
        // A draft beside the prompt cache changes no flag: `--cache-ram N` beside `--draft` is
        // taken as given (the saved state carries the draft's side), 0 is off, and an unset flag
        // reads the default's budget, the draft's start no different from any other's. Mutants:
        // the refusal of the flag beside a draft restored, a draft that turns the default off.
        let ram = |flags: &str| parsed(flags).unwrap().cache.ram;
        assert_eq!(
            ram("--hf o/r --draft lookup --cache-ram 256"),
            Some(256 << 20)
        );
        assert_eq!(ram("--hf o/r --draft lookup --cache-ram 0"), Some(0));
        assert_eq!(ram("--hf o/r --draft lookup"), None);
        assert_eq!(ram("--hf o/r --cache-ram 256"), Some(256 << 20));
        let line = |asked: Option<u64>| {
            use crate::agent::cacheram::{Ram, budget};
            const GIB: u64 = 1 << 30;
            Ram::of(asked, true, || budget(32 * GIB, 100 * GIB, 8 * GIB)).line("qwen35moe")
        };
        assert_eq!(
            line(ram("--hf o/r --draft lookup")),
            "bloomery-serve-metal: prompt cache of up to 4294967296 bytes (default: one eighth of \
             this Mac's 34359738368 bytes of memory was the least of the three bounds)",
            "a draft with no --cache-ram takes the default budget"
        );
        assert_eq!(
            line(ram("--hf o/r --draft lookup --cache-ram 512")),
            "bloomery-serve-metal: prompt cache of up to 536870912 bytes (--cache-ram)"
        );
        assert_eq!(
            line(ram("--hf o/r --draft lookup --cache-ram 0")),
            "bloomery-serve-metal: prompt cache off (--cache-ram 0)"
        );
        // The words the fit check names the asked flags in are the flags given. Mutant: a
        // `cache_asked` that names one flag.
        assert_eq!(cache_asked(&a), Some("--cache-ram and --slot-save-path"));
        assert_eq!(
            cache_asked(&parsed("--hf o/r --cache-ram 0").unwrap()),
            Some("--cache-ram")
        );
        assert_eq!(
            cache_asked(&parsed("--hf o/r --slot-save-path /d").unwrap()),
            Some("--slot-save-path")
        );
        assert_eq!(cache_asked(&none), None);
        let e = parsed("--hf o/r --checkpoint-budget 0").unwrap_err();
        assert!(
            e.message
                .starts_with("--checkpoint-budget \"0\": expected bytes above 0"),
            "{}",
            e.message
        );
        // `--cache-ttl` is taken and reaches the server's slot as given; 0 and none are never.
        // Mutants: `Args::slots` without it, the TTL's old refusal restored.
        for (flags, want) in [
            ("--cache-ttl 60", Some(std::time::Duration::from_secs(60))),
            (
                "--cache-ttl 60 --cache-ttl 5",
                Some(std::time::Duration::from_secs(5)),
            ),
            ("--cache-ttl 0", None),
            ("--port 0", None),
        ] {
            let slots = parsed(&format!("--hf o/r {flags}")).expect(flags).slots();
            assert_eq!(slots.cache_ttl, want, "{flags}");
            assert_eq!(slots.parallel, 1, "{flags}");
        }
        assert_eq!(
            parsed("--hf o/r --queue-depth 3")
                .unwrap()
                .slots()
                .queue_depth,
            Some(3)
        );
        // The usage says what the flags above say, so a flag that comes alive changes it.
        assert!(
            !USAGE.contains("later round"),
            "the usage names no flag that arrives later: the give-back is refused by its support cell"
        );
        assert!(
            USAGE.contains("--cache-ttl SECONDS")
                && USAGE.contains("prefills again")
                && !USAGE.contains("--cache-ram, --cache-ttl"),
            "the usage says what --cache-ttl expires"
        );
        for flag in serve::flag::CACHE {
            assert!(USAGE.contains(flag), "{flag} is in the usage");
        }
    }

    /// `--no-keep-cache` takes no value (the flag after it is its own, and the agent scan leaves it
    /// in the arguments), turns the keep of the cache across a restart off, is refused by name
    /// with no `--slot-save-path` (it would turn off nothing), and is in the usage. Mutants: the
    /// flag taking the next argument as its value, the keep left on, the refusal skipped, the
    /// usage line left out.
    #[test]
    fn no_keep_cache_turns_the_keep_off_and_needs_the_folder() {
        assert!(
            parsed("--slot-save-path /d").unwrap().cache.keeps(),
            "on by default"
        );
        let a = parsed("--slot-save-path /d --no-keep-cache --port 7").unwrap();
        assert!(!a.cache.keeps());
        assert_eq!(a.port, 7, "the flag after it is its own");
        let e = parsed("--no-keep-cache").unwrap_err();
        assert!(
            e.message.contains("--no-keep-cache") && e.message.contains("--slot-save-path"),
            "{}",
            e.message
        );
        let (agent, rest) = take_agent(&line("--no-keep-cache --json")).expect("taken");
        assert!(agent.json, "--json is a flag of its own");
        assert_eq!(rest, line("--no-keep-cache"));
        assert!(USAGE.contains(serve::flag::NO_KEEP_CACHE), "in the usage");
    }

    /// The model flags: `-m`, `--model-file` and `--hf` name the model once, none leaves it to a
    /// start by name, and `--model` is not a path flag any more.
    #[test]
    fn the_model_is_named_once_or_left_to_a_pick() {
        assert!(parsed("--port 0").expect("no model flag").model.is_none());
        let a = parsed("--model-file /x/folder").expect("a path");
        assert_eq!(a.model, Some(Source::File("/x/folder".to_owned())));
        let e = parsed("-m /x --hf o/r").unwrap_err();
        assert!(e.message.contains("named twice"), "{}", e.message);
        let e = parsed("--model /x/folder").unwrap_err();
        assert_eq!(e.message, "unknown flag --model");
    }

    /// The draft flags go together or are refused by name; `BLOOMERY_MTP_WIDTH` beside no draft
    /// is refused too.
    #[test]
    fn the_draft_flags_are_checked_together() {
        // PIN(2026-12-08): `--draft mtp` without `--mtp` defers to in-file MTP (Qwen4) or
        // `ModelFile::discover_mtp()` at open time; `open()` still refuses with
        // `Code::Usage` naming `--mtp SIDECAR` when no unambiguous sidecar exists.
        let mtp_auto = parsed("-m /x --draft mtp").expect("--draft mtp without --mtp");
        assert_eq!(mtp_auto.draft, Some(Draft::Mtp));
        assert!(mtp_auto.mtp.is_none());
        assert!(parsed("-m /x --no-mmproj").unwrap().no_mmproj);
        assert!(!parsed("-m /x").unwrap().no_mmproj);
        assert!(
            parsed("-m /x --mtp /s")
                .unwrap_err()
                .message
                .contains("--draft mtp")
        );
        assert!(parsed("-m /x --draft lookup --mtp /s").is_err());
        assert!(
            parsed("-m /x --draft spark")
                .unwrap_err()
                .message
                .contains("lookup or mtp")
        );
        let e = parse(Some("fixed"), &line("-m /x")).unwrap_err();
        assert!(
            e.message.contains("BLOOMERY_MTP_WIDTH=fixed"),
            "{}",
            e.message
        );
        assert_eq!(e.code, Code::Lever, "a BLOOMERY_* value is a lever's class");
        let bad = parse(Some("sideways"), &line("-m /x --draft lookup")).unwrap_err();
        assert_eq!(bad.code, Code::Lever, "{}", bad.message);
        assert!(parse(Some("fixed"), &line("-m /x --draft lookup")).is_ok());
    }

    /// A file a flag names that is not there is `no-model` before anything is picked: the
    /// template, and the sidecar of `--draft mtp`; a slot save directory that is none is a usage
    /// refusal. Mutant: a `check_files` that returns `Ok`.
    #[test]
    fn a_flag_that_names_a_missing_file_is_no_model() {
        let dir = std::env::temp_dir().join(format!("bloomery-flags-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch dir");
        let there = dir.join("t.jinja");
        std::fs::write(&there, "{{ x }}").expect("a template");
        let gone = dir.join("gone");
        let ok = format!("-m /x --chat-template-file {}", there.display());
        assert!(check_files(&parsed(&ok).expect("parses")).is_ok());
        let no_template = format!("-m /x --chat-template-file {}", gone.display());
        let e = check_files(&parsed(&no_template).expect("parses")).unwrap_err();
        assert_eq!(e.code, Code::NoModel);
        assert!(e.message.contains("--chat-template-file"), "{}", e.message);
        let no_sidecar = format!("-m /x --draft mtp --mtp {}", gone.display());
        let e = check_files(&parsed(&no_sidecar).expect("parses")).unwrap_err();
        assert_eq!(e.code, Code::NoModel);
        assert!(e.message.contains("--mtp"), "{}", e.message);
        let sidecar = format!("-m /x --draft mtp --mtp {}", dir.display());
        assert!(check_files(&parsed(&sidecar).expect("parses")).is_ok());
        // The slot save directory is a flag's directory, checked here with the files, so that a
        // typo ends the start (64) before the fetch and the load; a directory that is there passes.
        // Mutant: the directory check left to the open.
        let no_dir = format!("-m /x --slot-save-path {}", gone.display());
        let e = check_files(&parsed(&no_dir).expect("parses")).unwrap_err();
        assert_eq!(e.code, Code::Usage);
        assert_eq!(
            e.message,
            format!("--slot-save-path {}: no such directory", gone.display())
        );
        let a_file = format!("-m /x --slot-save-path {}", there.display());
        assert!(
            check_files(&parsed(&a_file).expect("parses")).is_err(),
            "a file is no directory"
        );
        let a_dir = format!("-m /x --slot-save-path {}", dir.display());
        assert!(check_files(&parsed(&a_dir).expect("parses")).is_ok());
        std::fs::remove_dir_all(dir).expect("cleaned");
    }

    /// The bounds resolve over the default of the tower that opens: an Inkling 2 tower found with
    /// no `--mmproj` opens at 1 and 1,024, a Qwen4 one at 8 and 1,024, and a flag moves only the
    /// limit it names. A flag that leaves the pair out of order against that default (a maximum
    /// of 4 under Qwen4's minimum of 8, a minimum of 2,000 over the 1,024 maximum) is refused by
    /// name; bounds no tower takes are a usage refusal naming the flags. Mutants: `over` that
    /// reads the flags over the wrong tower's default; `unused` that passes a set bound.
    #[test]
    fn the_bounds_resolve_over_the_default_of_the_tower_that_opens() {
        let inkling = TokenLimits::new(1, 1024).expect("limits");
        let qwen = TokenLimits::new(IMAGE_MIN_DEFAULT, IMAGE_MAX_DEFAULT).expect("limits");
        let pair = |l: TokenLimits| (l.min(), l.max());
        let none = ImageBounds::default();
        assert_eq!(pair(none.over(inkling).expect("default")), (1, 1024));
        assert_eq!(pair(none.over(qwen).expect("default")), (8, 1024));
        let max = ImageBounds {
            min: None,
            max: Some(512),
        };
        assert_eq!(pair(max.over(inkling).expect("max moves")), (1, 512));
        assert_eq!(pair(max.over(qwen).expect("max moves")), (8, 512));
        let small = ImageBounds {
            min: None,
            max: Some(4),
        };
        assert_eq!(pair(small.over(inkling).expect("1 to 4")), (1, 4));
        let e = small.over(qwen).expect_err("8 over 4");
        assert!(e.contains("--image-min-tokens/--image-max-tokens"), "{e}");
        let min = ImageBounds {
            min: Some(2000),
            max: None,
        };
        assert!(min.over(inkling).is_err(), "2,000 over the 1,024 maximum");
        let big = ImageBounds {
            min: None,
            max: Some(IMAGE_MAX_CAP),
        };
        assert_eq!(pair(big.over(inkling).expect("the cap")), (1, 4096));
        let past = ImageBounds {
            min: None,
            max: Some(IMAGE_MAX_CAP + 1),
        };
        assert!(past.over(inkling).unwrap_err().contains("cap of 4096"));
        assert!(none.unused().is_ok(), "no flag, nothing to refuse");
        for (bounds, words) in [
            (min, "--image-min-tokens"),
            (max, "--image-max-tokens"),
            (
                ImageBounds {
                    min: Some(2),
                    max: Some(8),
                },
                "--image-min-tokens and --image-max-tokens",
            ),
        ] {
            let e = bounds.unused().expect_err(words);
            assert_eq!(e.code, Code::Usage, "{}", e.message);
            assert!(
                e.message.starts_with(words) && e.message.contains("no image tower"),
                "{}",
                e.message
            );
        }
    }

    /// The image flags: `--mmproj` alone takes images at 8 to 1,024 tokens, the limits move them,
    /// and each contradiction is refused by name: a maximum past the cap, limits beside
    /// `--no-mmproj`, `--mmproj` beside `--no-mmproj`, a minimum above the maximum; a missing
    /// encoder file is `no-model`. Limits with no `--mmproj` are kept for the tower the start
    /// finds ([`ImageBounds`]), not refused here. Mutants: an `input` that takes any maximum; an
    /// `input` that refuses limits with no encoder file (an auto-found tower could not be bounded).
    #[test]
    fn the_image_flags_are_checked_together() {
        let a = parsed("-m /x").expect("no image");
        assert_eq!(a.image, None);
        let a = parsed("-m /x --mmproj /p.gguf").expect("an image input");
        let image = a.image.expect("an image input");
        assert_eq!(image.mmproj, PathBuf::from("/p.gguf"));
        assert_eq!((image.limits.min(), image.limits.max()), (8, 1024));
        let a = parsed("-m /x --mmproj /p.gguf --image-min-tokens 64 --image-max-tokens 4096")
            .expect("limits at the cap");
        let limits = a.image.expect("an image input").limits;
        assert_eq!((limits.min(), limits.max()), (64, 4096));
        for (line, needle) in [
            (
                "-m /x --mmproj /p.gguf --image-max-tokens 4097",
                "cap of 4096",
            ),
            ("-m /x --no-mmproj --image-max-tokens 512", "no image input"),
            ("-m /x --mmproj /p.gguf --no-mmproj", "contradict"),
            (
                "-m /x --mmproj /p.gguf --image-min-tokens 2048 --image-max-tokens 1024",
                "--image-min-tokens/--image-max-tokens",
            ),
            (
                "-m /x --mmproj /p.gguf --image-max-tokens many",
                "--image-max-tokens",
            ),
        ] {
            let e = parsed(line).expect_err(line);
            assert_eq!(e.code, Code::Usage, "{line}: {}", e.message);
            assert!(e.message.contains(needle), "{line}: {}", e.message);
        }
        assert_eq!(parsed("-m /x --no-mmproj").expect("none").image, None);
        let kept = parsed("-m /x --image-min-tokens 2 --image-max-tokens 512")
            .expect("limits with no --mmproj bound the tower a start finds");
        assert_eq!(kept.image, None);
        assert_eq!(
            kept.image_bounds,
            ImageBounds {
                min: Some(2),
                max: Some(512)
            }
        );
        assert_eq!(
            parsed("-m /x").expect("none").image_bounds,
            ImageBounds::default()
        );
        let both = parsed("-m /x --mmproj /p.gguf --image-max-tokens 512").expect("parses");
        assert_eq!(
            both.image_bounds.max,
            Some(512),
            "kept beside the file's own"
        );
        let gone = parsed("-m /x --mmproj /bloomery-no-such-mmproj.gguf").expect("parses");
        let e = check_files(&gone).unwrap_err();
        assert_eq!(e.code, Code::NoModel);
        assert!(e.message.contains("--mmproj"), "{}", e.message);
    }

    /// The text a bare start prints names every model the rows hold.
    #[test]
    fn the_models_text_lists_every_model_with_its_variants() {
        let text = models_text();
        for model in super::super::pick::models() {
            assert!(text.contains(model.name), "{text}");
        }
        assert!(
            text.contains("qwen3.6-35b-a3b  [mlx-4bit, Q4_K_M, UD-Q4_K_XL]"),
            "{text}"
        );
    }

    #[test]
    fn the_output_lang_flags_parse_and_refuse_invalid_combinations() {
        use serve::script::{Scope, ScriptSet, Strength};
        let a = parsed("-m /x --output-lang ko").expect("ko default");
        let f = a.script_filter.expect("some");
        assert_eq!(f.scripts, ScriptSet::KOREAN);
        assert_eq!(f.strength, Strength::default());
        assert_eq!(f.scope, Scope::Answer);

        let a = parsed("-m /x --output-lang ko --output-lang-bias hard --output-lang-scope all")
            .expect("ko hard all");
        let f = a.script_filter.expect("some");
        assert_eq!(f.strength, Strength::Hard);
        assert_eq!(f.scope, Scope::All);
        assert!(f.gloss, "the Hanja gloss is on unless a flag turns it off");

        let a = parsed("-m /x --output-lang ko --output-lang-gloss off").expect("ko, no gloss");
        assert!(!a.script_filter.expect("some").gloss);

        let e = parsed("-m /x --output-lang-bias hard").expect_err("bias without lang");
        assert_eq!(e.code, Code::Usage, "{}", e.message);
        assert!(e.message.contains("--output-lang"), "{}", e.message);
    }
}
