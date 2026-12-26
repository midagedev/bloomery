//! The model catalog: the models bloomery starts by name, and for each one the files it can start
//! from. A row is a file of a Hugging Face repo at a pinned revision: a GGUF set (a quant tag of
//! the repo) or a safetensors checkpoint folder (the repo's one model, served as stored).
//!
//! The catalog is data and one rule. [`pick`] ranks a model's rows for a card class
//! ([`order`] of the placement's [`CardClass`]), leaves out what a start by name never takes on its own (a format that
//! is explicit-only, a row nobody has verified), and asks its caller for what only the machine can
//! say: whether the repo holds the row and how much is left to download ([`Avail`]), and whether
//! the seat's plan holds ([`Plan`]). The best-ranked row at the fastest placement tier wins: a plan
//! the cards hold whole, then one that needs the host's memory, then one paged from NVMe. Rows are
//! asked in rank order, and a row that cannot beat the best plan in hand is not asked: after a
//! plan the cards hold whole none can, after one that needs the host the rows too large for the
//! cards alone cannot. Such a row costs no listing, no header and no plan.
//!
//! `tools/catalog.tsv` is [`print`]'s committed copy.

pub mod recommend;
mod rows;

use std::cmp::Reverse;
use std::fmt;
use std::path::Path;

use bloomery_placement::placement::devices::CardClass;

use crate::{Entry, HfError};

/// The revision of a row whose repo's tables pin no commit.
pub const FLOATING: &str = "main";

/// How a row's files are stored in its repo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A GGUF set of the repo; the row's variant is its quant tag (`--hf <repo>:<variant>`).
    Gguf,
    /// A safetensors checkpoint folder, the repo's one model (`--hf <repo>`).
    Folder,
}

/// What a row's weights are stored as: the key the card classes order by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// NVIDIA's FP4-Local folder: NVFP4 experts with compressed block scales.
    Fp4Local,
    /// A ModelOpt NVFP4 folder.
    Nvfp4,
    /// A GGUF set or a checkpoint folder whose routed experts are MXFP4.
    Mxfp4,
    /// A GGUF set of 8-bit weights (`Q8_0`).
    Gguf8,
    /// A GGUF set of 6-bit weights (`Q6_K`).
    Gguf6,
    /// A GGUF set of 5-bit weights (`Q5_K_M`).
    Gguf5,
    /// A GGUF set of 4-bit weights (`Q4_K_M`, `UD-Q4_K_XL`).
    Gguf4,
    /// A GGUF set of 3-bit weights (`Q3_K_M`, `UD-Q3_K_XL`).
    Gguf3,
    /// A GGUF set of 2-bit weights (`UD-IQ2_XXS`).
    Gguf2,
    /// A checkpoint folder of block-scaled FP8 dense weights and MXFP4 experts (ERNIE 5.5's
    /// release).
    Fp8Mxfp4,
}

impl Format {
    /// Every format, the explicit-only ones included.
    pub const ALL: [Format; 10] = [
        Format::Fp4Local,
        Format::Nvfp4,
        Format::Mxfp4,
        Format::Gguf8,
        Format::Gguf6,
        Format::Gguf5,
        Format::Gguf4,
        Format::Gguf3,
        Format::Gguf2,
        Format::Fp8Mxfp4,
    ];

    /// Whether a start by name takes a row of this format on its own. The 8-, 6- and 5-bit sets
    /// give speed up for accuracy, so only a start that names the row takes them.
    pub const fn automatic(self) -> bool {
        !matches!(self, Format::Gguf8 | Format::Gguf6 | Format::Gguf5)
    }

    /// The spelling `tools/catalog.tsv` and the JSON contract use.
    pub const fn name(self) -> &'static str {
        match self {
            Format::Fp4Local => "fp4-local",
            Format::Nvfp4 => "nvfp4",
            Format::Mxfp4 => "mxfp4",
            Format::Gguf8 => "gguf8",
            Format::Gguf6 => "gguf6",
            Format::Gguf5 => "gguf5",
            Format::Gguf4 => "gguf4",
            Format::Gguf3 => "gguf3",
            Format::Gguf2 => "gguf2",
            Format::Fp8Mxfp4 => "fp8-mxfp4",
        }
    }
}

/// Where a native FP4 product runs, the FP4 folders come first, the FP4-Local folder before the
/// NVFP4 one (the faster of the two on the Spark's rows). The FP8 + MXFP4 folder is last in every
/// order: no model has it beside another format.
const FP4_FIRST: &[Format] = &[
    Format::Fp4Local,
    Format::Nvfp4,
    Format::Gguf4,
    Format::Mxfp4,
    Format::Gguf3,
    Format::Gguf2,
    Format::Fp8Mxfp4,
];

/// Without native FP4 products an FP4 folder gains nothing from its format, so it ranks after
/// every GGUF.
const GGUF_FIRST: &[Format] = &[
    Format::Gguf4,
    Format::Mxfp4,
    Format::Gguf3,
    Format::Gguf2,
    Format::Fp4Local,
    Format::Nvfp4,
    Format::Fp8Mxfp4,
];

/// The automatic formats of `class`, best first; a row whose format is not here is never ranked.
pub const fn order(class: CardClass) -> &'static [Format] {
    match class {
        CardClass::Ampere => GGUF_FIRST,
        CardClass::Blackwell | CardClass::Gb10 => FP4_FIRST,
    }
}

/// The spelling the JSON contract uses for `class`.
pub const fn class_name(class: CardClass) -> &'static str {
    match class {
        CardClass::Ampere => "ampere",
        CardClass::Blackwell => "blackwell",
        CardClass::Gb10 => "gb10",
    }
}

/// Whether the maintainers run a row's file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The file is one the maintainers run; `evidence` says where the repo records it.
    Verified { evidence: &'static str },
    /// Listed and startable by name, never picked on its own; `why` says what is missing.
    Unverified { why: &'static str },
}

impl Status {
    /// Whether the row is verified.
    pub const fn is_verified(self) -> bool {
        matches!(self, Status::Verified { .. })
    }

    /// The evidence of a verified row, or what an unverified one lacks.
    pub const fn note(self) -> &'static str {
        match self {
            Status::Verified { evidence } => evidence,
            Status::Unverified { why } => why,
        }
    }
}

/// One file of a repo a model can start from.
#[derive(Debug, PartialEq, Eq)]
pub struct Row {
    /// The quant tag of a GGUF set, or the folder's short name (`nvfp4`, `fp4-local`, `mxfp4`).
    pub variant: &'static str,
    pub kind: Kind,
    /// The Hugging Face repo, `<owner>/<name>`.
    pub repo: &'static str,
    /// A commit of the repo, or [`FLOATING`] where the repo's tables pin none.
    pub revision: &'static str,
    pub format: Format,
    /// Decimal bytes of the files: exact where a table of the repo holds them, else the docs'
    /// figure, `None` where neither does. An estimate the listing replaces.
    pub bytes: Option<u64>,
    pub status: Status,
}

impl Row {
    /// The `--hf` value that names this row's files.
    pub fn hf(&self) -> String {
        match self.kind {
            Kind::Gguf => format!("{}:{}", self.repo, self.variant),
            Kind::Folder => self.repo.to_owned(),
        }
    }

    /// Whether the row's revision is a commit rather than [`FLOATING`].
    pub fn is_pinned(&self) -> bool {
        self.revision != FLOATING
    }
}

/// A model the catalog names and the rows it can start from.
#[derive(Debug, PartialEq, Eq)]
pub struct Model {
    /// The catalog key, lowercase.
    pub name: &'static str,
    /// Other spellings; a seat word is one for the single model that is its seat's default.
    pub aliases: &'static [&'static str],
    /// The `--model` word of the seat that serves the model.
    pub seat: &'static str,
    /// A `general.architecture` string of `tools/arch-registry.tsv`.
    pub arch: &'static str,
    pub rows: &'static [Row],
}

impl Model {
    /// The row named `variant`, ignoring ASCII case.
    pub fn row(&self, variant: &str) -> Option<&'static Row> {
        let rows: &'static [Row] = self.rows;
        rows.iter()
            .find(|row| row.variant.eq_ignore_ascii_case(variant))
    }

    fn answers_to(&self, name: &str) -> bool {
        self.name.eq_ignore_ascii_case(name)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(name))
    }
}

/// Why a catalog target was refused.
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("model {name:?} is not in the catalog; its models: {}", .names.join(", "))]
    UnknownModel {
        name: String,
        names: Vec<&'static str>,
    },
    #[error("{model} has no variant {variant:?}; its variants: {}", .variants.join(", "))]
    UnknownVariant {
        model: &'static str,
        variant: String,
        variants: Vec<&'static str>,
    },
    #[error("{0:?}: a catalog target is NAME or NAME:VARIANT, each part non-empty")]
    Empty(String),
}

/// Every model of the catalog.
pub fn models() -> &'static [Model] {
    rows::MODELS
}

/// The model `name` is, by its name, an alias or its seat word, ignoring ASCII case.
pub fn find(name: &str) -> Result<&'static Model, CatalogError> {
    models()
        .iter()
        .find(|model| model.answers_to(name))
        .ok_or_else(|| CatalogError::UnknownModel {
            name: name.to_owned(),
            names: models().iter().map(|model| model.name).collect(),
        })
}

/// A catalog model and, when the target names one, its variant: `NAME` or `NAME:VARIANT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogRef {
    pub model: &'static Model,
    /// The row's own spelling of the variant the target named.
    pub variant: Option<&'static str>,
}

impl CatalogRef {
    /// `NAME[:VARIANT]` where NAME is a model's name, alias or seat word and VARIANT one of its
    /// rows, each ignoring ASCII case. An unknown name or variant is refused listing the known
    /// ones.
    pub fn parse(s: &str) -> Result<CatalogRef, CatalogError> {
        let (name, variant) = match s.split_once(':') {
            Some((name, variant)) => (name, Some(variant)),
            None => (s, None),
        };
        if name.is_empty() || variant == Some("") {
            return Err(CatalogError::Empty(s.to_owned()));
        }
        let model = find(name)?;
        let variant = variant
            .map(|v| {
                model
                    .row(v)
                    .map(|row| row.variant)
                    .ok_or_else(|| CatalogError::UnknownVariant {
                        model: model.name,
                        variant: v.to_owned(),
                        variants: model.rows.iter().map(|row| row.variant).collect(),
                    })
            })
            .transpose()?;
        Ok(CatalogRef { model, variant })
    }
}

impl fmt::Display for CatalogRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.variant {
            Some(variant) => write!(f, "{}:{variant}", self.model.name),
            None => f.write_str(self.model.name),
        }
    }
}

/// What a pick reads of the machine: the card class that orders the formats, the memory of its
/// cards and the room the download cache has.
#[derive(Clone, Copy, Debug)]
pub struct Machine {
    pub class: CardClass,
    /// The memory of every card together: a row whose files are larger than this cannot be held
    /// by the cards alone ([`Tier::Cards`]).
    pub card_bytes: u64,
    pub cache_free_bytes: u64,
}

/// What the repo's listing and the cache say of one row's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Avail {
    /// The repo holds the files, `download_bytes` of them still to fetch: none when the cache
    /// holds a verified set. Of those, `held` are already on the volume as a file or a part the
    /// fetch resumes ([`crate::fetch::held_bytes`]), and the fetch does not write them again.
    Present { download_bytes: u64, held: u64 },
    /// The listing lacks the row's set.
    NotInRepo,
    /// No listing could be read, and no verified set is cached.
    OfflineUncached,
}

/// Where a plan puts the weights, fastest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    /// The cards hold every weight.
    Cards,
    /// The host's memory holds the rest.
    Host,
    /// Part of the rest is paged from NVMe.
    Paged,
}

impl Tier {
    /// The spelling a rejection word and the JSON contract use.
    pub const fn name(self) -> &'static str {
        match self {
            Tier::Cards => "cards",
            Tier::Host => "host",
            Tier::Paged => "paged",
        }
    }
}

/// How sure a plan is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The seat planned the row's own header.
    Planned,
    /// Decided from bytes alone, no header read.
    Estimate,
}

/// The seat's plan for one row, when it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub place: String,
    pub ctx: u64,
    pub slots: u64,
    /// Weight bytes the plan leaves on the host.
    pub host_bytes: u64,
    /// Of those, the bytes paged from NVMe.
    pub paged_bytes: u64,
    /// The seat's tiers as its plan line wrote them (`tiers`, an array of the `plan` event's
    /// tier objects), passed through as written; `None` where the seat stated none.
    pub tiers: Option<serde_json::Value>,
    pub fit: Fit,
    /// The bytes the plan takes of the memory it is made in, the host's and every card's together
    /// (the plan line's `need`: weights, context and what the plan reserves); `None` where the
    /// plan line stated no need.
    pub need_bytes: Option<u64>,
}

impl Plan {
    /// The slowest place the plan puts weights.
    pub fn tier(&self) -> Tier {
        if self.paged_bytes > 0 {
            Tier::Paged
        } else if self.host_bytes > 0 {
            Tier::Host
        } else {
            Tier::Cards
        }
    }
}

/// The seat's refusal of one row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The refusal's code, as the plan's JSON names it.
    pub code: String,
    /// Bytes the plan asked for, where it says.
    pub need_bytes: Option<u64>,
    /// The room those bytes were asked of (the memory that was short, as the plan names it),
    /// where the plan says; `need_bytes` less this is what the plan was short by.
    pub room_bytes: Option<u64>,
    /// The largest context at which the refused plan holds in that room, where the plan found one
    /// (in the unit of the flag its refusal offers).
    pub ctx_fits: Option<u64>,
}

impl Refusal {
    /// A refusal with `code` and no figure.
    pub fn of_code(code: impl Into<String>) -> Refusal {
        Refusal {
            code: code.into(),
            need_bytes: None,
            room_bytes: None,
            ctx_fits: None,
        }
    }
}

/// What a refused plan took, what it had and the largest context that holds in it
/// ([`Outcome::nearest_refusal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lacking {
    pub need: u64,
    pub room: u64,
    pub ctx_fits: Option<u64>,
}

/// Why a row was not picked: one word each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    /// The row's format is explicit-only and the start did not name the row.
    ExplicitOnly,
    /// Nobody has verified the row and the start did not name it.
    Unverified,
    /// The repo's listing lacks the row's set.
    NotInRepo,
    /// No listing could be read and no verified set is cached.
    OfflineUncached,
    /// The row holds the memory and the models volume cannot take its download, while another
    /// row holds both and is picked in its place: the bytes the volume lacks
    /// ([`recommend::disk_short`]).
    DiskShort(u64),
    /// The seat's plan refused the row.
    Plan {
        code: String,
        need_bytes: Option<u64>,
        /// The room the plan was short in and the largest context that holds there
        /// ([`Refusal`]), where the refusal said.
        room_bytes: Option<u64>,
        ctx_fits: Option<u64>,
    },
    /// The seat plans the row only from its whole files ([`plans_from_header`]) and the cache
    /// holds not all of them: no plan was asked, since a header-only copy would be refused.
    NeedsDownload,
    /// The row holds, but only at this slower tier, while a lower-ranked row holds at a faster one.
    Slower(Tier),
    /// A better-ranked row was picked, or ranks above it at the same or a faster tier. The row
    /// below a pick is not asked about: it may or may not hold.
    RankedBelow,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Reason::ExplicitOnly => f.write_str("explicit-only"),
            Reason::Unverified => f.write_str("unverified"),
            Reason::NotInRepo => f.write_str("not-in-repo"),
            Reason::OfflineUncached => f.write_str("offline-uncached"),
            Reason::DiskShort(_) => f.write_str("disk-short"),
            Reason::Plan { code, .. } => write!(f, "plan:{code}"),
            Reason::NeedsDownload => f.write_str("needs-download"),
            Reason::Slower(tier) => f.write_str(tier.name()),
            Reason::RankedBelow => f.write_str("ranked-below"),
        }
    }
}

impl Reason {
    /// The bytes the models volume lacks, for a row left out for the disk.
    #[must_use]
    pub fn disk_short(&self) -> Option<u64> {
        match self {
            Reason::DiskShort(bytes) => Some(*bytes),
            _ => None,
        }
    }
}

/// The row a pick chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picked {
    pub row: &'static Row,
    pub plan: Plan,
    /// Bytes still to fetch; 0 when the cache holds a verified set.
    pub download_bytes: u64,
    /// The bytes the cache's volume lacks for `download_bytes` ([`recommend::disk_short`]): the
    /// row is picked by its plan alone, and a start refuses it for this.
    pub disk_short: Option<u64>,
}

/// A row a pick did not choose and the one word why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rejected {
    pub row: &'static Row,
    pub why: Reason,
}

/// What a pick decided: the chosen row, if any, and every other candidate with its reason, in the
/// model's row order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub picked: Option<Picked>,
    /// The row that holds on this machine with nothing else holding the room, where the pick was
    /// asked for it ([`recommend::decide`]); `None` for a pick that asked only the room now, and
    /// for a model no row of which holds even the empty machine.
    pub machine_picked: Option<recommend::MachinePicked>,
    pub rejected: Vec<Rejected>,
}

/// The refusal of the row the room came nearest to holding among `whys`: the plan's refusals that
/// say what they needed and had, the one least short. Its figures are what a no-fit refusal names,
/// all three read from the one refusal. A seat with a pick of its own reads its rejections through
/// this too.
pub fn nearest_refusal<'a>(whys: impl IntoIterator<Item = &'a Reason>) -> Option<Lacking> {
    whys.into_iter()
        .filter_map(|why| match why {
            Reason::Plan {
                need_bytes: Some(need),
                room_bytes: Some(room),
                ctx_fits,
                ..
            } => Some(Lacking {
                need: *need,
                room: *room,
                ctx_fits: *ctx_fits,
            }),
            _ => None,
        })
        .min_by_key(|lacking| lacking.need.saturating_sub(lacking.room))
}

impl Outcome {
    /// The refusal of the row the room came nearest to holding ([`nearest_refusal`]).
    pub fn nearest_refusal(&self) -> Option<Lacking> {
        nearest_refusal(self.rejected.iter().map(|rejected| &rejected.why))
    }

    /// The least `need_bytes` among the seat's refusals, the figure a no-fit refusal names.
    pub fn least_need_bytes(&self) -> Option<u64> {
        self.rejected
            .iter()
            .filter_map(|rejected| match rejected.why {
                Reason::Plan { need_bytes, .. } => need_bytes,
                _ => None,
            })
            .min()
    }
}

/// The best-ranked row of `target`'s model that holds on `machine`, at the fastest tier that has
/// one, and every other candidate with a reason. The candidates are the named variant alone, or
/// every row of the model; a start that names no variant leaves out the explicit-only formats and
/// the unverified rows. The rows are asked in rank order: `avail` says what the listing and the
/// cache hold of a row, `probe` plans it. A row that cannot beat the best plan in hand is not
/// asked ([`ceiling`]) and is [`Reason::RankedBelow`].
///
/// Memory and disk are two verdicts, and a start takes what can start
/// ([`recommend::prefer_disk`]). Among the rows that hold, the pick is the best one the cache's
/// volume can take; a better one it cannot take is [`Reason::DiskShort`] with the bytes it lacks.
/// Where no row that holds fits the volume, the pick is the best by memory and its
/// [`Picked::disk_short`] says the bytes the volume lacks: the start refuses it, with no row left
/// out for the disk.
pub fn pick(
    target: &CatalogRef,
    machine: &Machine,
    avail: &mut dyn FnMut(&'static Row) -> Avail,
    probe: &mut dyn FnMut(&'static Row) -> Result<Plan, Refusal>,
) -> Outcome {
    let model = target.model;
    let named = target.variant.is_some();
    let mut order: Vec<&'static Row> = model
        .rows
        .iter()
        .filter(|row| target.variant.is_none_or(|variant| row.variant == variant))
        .collect();
    order.sort_by_key(|row| (rank(machine.class, row), Reverse(row.bytes.unwrap_or(0))));

    let mut rejected: Vec<Rejected> = Vec::new();
    let mut held: Vec<(&'static Row, u64, Plan, Option<u64>)> = Vec::new();
    // The fastest tier among the held rows the volume takes, and among all held rows.
    let mut best_taken: Option<Tier> = None;
    let mut best: Option<Tier> = None;
    for row in order {
        if let Err(why) = policy(row, named) {
            rejected.push(Rejected { row, why });
            continue;
        }
        if best_taken.is_some_and(|best| ceiling(row, machine) >= best) {
            rejected.push(Rejected {
                row,
                why: Reason::RankedBelow,
            });
            continue;
        }
        let (download_bytes, disk_short) = match screen(row, machine, avail) {
            Ok(read) => read,
            Err(why) => {
                rejected.push(Rejected { row, why });
                continue;
            }
        };
        // A row the volume cannot take is the pick only where no row that holds fits it, so it
        // is asked while no better plan is in hand at all.
        if disk_short.is_some() && best.is_some_and(|best| ceiling(row, machine) >= best) {
            rejected.push(Rejected {
                row,
                why: Reason::RankedBelow,
            });
            continue;
        }
        match probe(row) {
            Ok(plan) => {
                let tier = plan.tier();
                best = Some(best.map_or(tier, |best| best.min(tier)));
                if disk_short.is_none() {
                    best_taken = Some(best_taken.map_or(tier, |best| best.min(tier)));
                }
                held.push((row, download_bytes, plan, disk_short));
            }
            Err(refusal) if refusal.code == NEEDS_DOWNLOAD => rejected.push(Rejected {
                row,
                why: Reason::NeedsDownload,
            }),
            Err(refusal) => rejected.push(Rejected {
                row,
                why: Reason::Plan {
                    code: refusal.code,
                    need_bytes: refusal.need_bytes,
                    room_bytes: refusal.room_bytes,
                    ctx_fits: refusal.ctx_fits,
                },
            }),
        }
    }

    // `held` is in rank order. The rows are preferred by tier first, then by rank, and the first
    // the volume takes wins; the rows before it in that order lack disk, and the rest that hold
    // are slower than it or rank below it.
    let mut preferred: Vec<usize> = (0..held.len()).collect();
    preferred.sort_by_key(|&at| (held[at].2.tier(), at));
    let disks: Vec<Option<u64>> = preferred.iter().map(|&at| held[at].3).collect();
    let taken = recommend::prefer_disk(&disks);
    let chosen = taken.map(|at| preferred[at]);
    let lacking: &[usize] = taken.map_or(&[], |at| &preferred[..at]);
    let mut picked: Option<Picked> = None;
    for (at, (row, download_bytes, plan, disk_short)) in held.into_iter().enumerate() {
        let tier = plan.tier();
        if Some(at) == chosen {
            picked = Some(Picked {
                row,
                plan,
                download_bytes,
                disk_short,
            });
        } else if lacking.contains(&at) {
            rejected.push(Rejected {
                row,
                why: Reason::DiskShort(disk_short.unwrap_or_default()),
            });
        } else if chosen.is_some_and(|chosen| at > chosen) {
            rejected.push(Rejected {
                row,
                why: Reason::RankedBelow,
            });
        } else {
            rejected.push(Rejected {
                row,
                why: Reason::Slower(tier),
            });
        }
    }
    rejected.sort_by_key(|r| model.rows.iter().position(|m| m.variant == r.row.variant));
    Outcome {
        picked,
        machine_picked: None,
        rejected,
    }
}

/// The one row a start by name may ask, with the rows [`policy`] leaves out: a pick of it needs
/// no plan to choose, since no other row competes for the place ([`sole`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sole {
    pub model: &'static Model,
    pub row: &'static Row,
    /// The model's other candidates, each with the reason of the policy, in the model's row order.
    pub rejected: Vec<Rejected>,
}

/// The row of `target` a pick asks alone: the named variant, or the model's one row that
/// [`policy`] lets a start take on its own. `None` where several rows are asked (the pick compares
/// their plans, and the best tier wins) or none is. A start whose row is [`Sole`] and whose set is
/// whole in the cache picks that row whatever the plan says of it: the plan only fills the pick's
/// fields ([`Sole::planned`]) or refuses it ([`Sole::refused`]).
pub fn sole(target: &CatalogRef) -> Option<Sole> {
    let named = target.variant.is_some();
    let mut asked: Option<&'static Row> = None;
    let mut rejected = Vec::new();
    let rows: &'static [Row] = target.model.rows;
    for row in rows
        .iter()
        .filter(|row| target.variant.is_none_or(|variant| row.variant == variant))
    {
        match policy(row, named) {
            Ok(()) => {
                if asked.replace(row).is_some() {
                    return None;
                }
            }
            Err(why) => rejected.push(Rejected { row, why }),
        }
    }
    asked.map(|row| Sole {
        model: target.model,
        row,
        rejected,
    })
}

impl Sole {
    /// What [`pick`] decides when the row's set is whole in the cache and the seat's plan holds as
    /// `plan`.
    pub fn planned(&self, plan: Plan) -> Outcome {
        Outcome {
            picked: Some(Picked {
                row: self.row,
                plan,
                download_bytes: 0,
                disk_short: None,
            }),
            machine_picked: None,
            rejected: self.rejected.clone(),
        }
    }

    /// What [`pick`] decides when the row's set is whole in the cache and the seat's plan refused
    /// it with `refusal`.
    pub fn refused(&self, refusal: Refusal) -> Outcome {
        let mut rejected = self.rejected.clone();
        rejected.push(Rejected {
            row: self.row,
            why: Reason::Plan {
                code: refusal.code,
                need_bytes: refusal.need_bytes,
                room_bytes: refusal.room_bytes,
                ctx_fits: refusal.ctx_fits,
            },
        });
        rejected.sort_by_key(|r| {
            self.model
                .rows
                .iter()
                .position(|m| m.variant == r.row.variant)
        });
        Outcome {
            picked: None,
            machine_picked: None,
            rejected,
        }
    }
}

/// The code a probe's [`Refusal`] carries for a row [`plans_from_header`] says cannot be planned
/// from a header-only copy, which the pick records as [`Reason::NeedsDownload`].
pub const NEEDS_DOWNLOAD: &str = "needs-download";

/// The architecture whose checkpoint folders carry per-layer constants as tensor data (the PLE
/// tables' offsets and sizes): the plan reads them, and a header-only copy holds zeros there.
const TENSOR_CONSTANTS_ARCH: &str = "qwen4exp";

/// Whether the seat can plan `row` of `model` from a header-only copy of its files. A checkpoint
/// folder of [`TENSOR_CONSTANTS_ARCH`] cannot: the plan refuses its zeroed constants, so such a row
/// is planned only once the cache holds every file. A GGUF set holds the same constants in its
/// header, and every other folder plans from its headers.
pub fn plans_from_header(model: &Model, row: &Row) -> bool {
    !(row.kind == Kind::Folder && model.arch == TENSOR_CONSTANTS_ARCH)
}

/// The fastest tier `row` can reach on `machine` without asking anything: the cards unless its
/// files are larger than all the cards' memory together, then the host's. A row of unknown size
/// may reach the cards.
fn ceiling(row: &Row, machine: &Machine) -> Tier {
    if row.bytes.is_some_and(|bytes| bytes > machine.card_bytes) {
        Tier::Host
    } else {
        Tier::Cards
    }
}

/// The row's place in the class's order; a format the order does not hold ranks last.
fn rank(class: CardClass, row: &Row) -> usize {
    order(class)
        .iter()
        .position(|format| *format == row.format)
        .unwrap_or(usize::MAX)
}

/// Whether a start may take `row` on its own: an explicit-only format and an unverified row only
/// when the start names it.
fn policy(row: &Row, named: bool) -> Result<(), Reason> {
    if named {
        return Ok(());
    }
    if !row.format.automatic() {
        return Err(Reason::ExplicitOnly);
    }
    if !row.status.is_verified() {
        return Err(Reason::Unverified);
    }
    Ok(())
}

/// The bytes still to fetch of a row that may be probed and the bytes the cache's volume lacks
/// for them ([`recommend::disk_short`]), or the reason it may not be probed. What the volume can
/// take is no reason: the row is planned by memory, and [`pick`] weighs the disk after.
fn screen(
    row: &'static Row,
    machine: &Machine,
    avail: &mut dyn FnMut(&'static Row) -> Avail,
) -> Result<(u64, Option<u64>), Reason> {
    match avail(row) {
        Avail::NotInRepo => Err(Reason::NotInRepo),
        Avail::OfflineUncached => Err(Reason::OfflineUncached),
        Avail::Present {
            download_bytes,
            held,
        } => Ok((
            download_bytes,
            recommend::disk_short(download_bytes, held, machine.cache_free_bytes),
        )),
    }
}

impl Fit {
    /// The spelling the JSON contract uses.
    pub const fn name(self) -> &'static str {
        match self {
            Fit::Planned => "planned",
            Fit::Estimate => "estimate",
        }
    }
}

/// What names a row's files in its repo: how they are stored, the repo and the variant. The
/// catalog's [`Row`] is one; a seat with a table of its own (the Mac's) names its rows the same
/// way and reads them through the same helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Files<'a> {
    pub kind: Kind,
    pub repo: &'a str,
    pub variant: &'a str,
}

impl<'a> From<&'a Row> for Files<'a> {
    fn from(row: &'a Row) -> Files<'a> {
        Files {
            kind: row.kind,
            repo: row.repo,
            variant: row.variant,
        }
    }
}

/// The files of `row` in the repo's listing `entries`: the GGUF set its quant tag names, or the
/// checkpoint's manifest when `index` is its verified cached index, otherwise the candidates
/// (all listed shards and top-level configs), an upper bound. `None` when the listing lacks
/// the set; a repo the listing makes ambiguous or incomplete is refused by name ([`HfError`]).
pub fn row_files<'a>(
    row: impl Into<Files<'a>>,
    entries: &[Entry],
    index: Option<&Path>,
) -> Result<Option<Vec<Entry>>, HfError> {
    let row = row.into();
    match row.kind {
        Kind::Gguf => {
            let sets = crate::gguf_sets(row.repo, entries)?;
            match crate::pick(row.repo, &sets, Some(row.variant)) {
                Ok(set) => Ok(Some(set.files.clone())),
                Err(HfError::NoGguf { .. } | HfError::NoMatch { .. }) => Ok(None),
                Err(e) => Err(e),
            }
        }
        Kind::Folder => match index {
            Some(index) => crate::checkpoint_manifest(row.repo, entries, index).map(Some),
            None => Ok(crate::checkpoint_files(entries)),
        },
    }
}

/// Whether `cached` (the verified files of the repo's cache) holds `file`: a verified file with
/// its path, size and digest.
#[must_use]
pub fn is_cached(file: &Entry, cached: &[Entry]) -> bool {
    cached
        .iter()
        .any(|c| c.path == file.path && c.size == file.size && c.digest == file.digest)
}

/// What the repo's listing `entries` and the cache's verified files `cached` say of `row`'s files:
/// the bytes of [`row_files`] the cache holds no verified copy of ([`is_cached`]), and of those
/// the bytes `held` says are on the volume already ([`crate::fetch::held_bytes`], capped at the
/// file's size), or [`Avail::NotInRepo`] when the listing lacks the set.
pub fn availability<'a>(
    row: impl Into<Files<'a>>,
    entries: &[Entry],
    cached: &[Entry],
    index: Option<&Path>,
    held: &dyn Fn(&Entry) -> Result<u64, HfError>,
) -> Result<Avail, HfError> {
    let Some(files) = row_files(row, entries, index)? else {
        return Ok(Avail::NotInRepo);
    };
    let (mut download_bytes, mut held_bytes) = (0_u64, 0_u64);
    for file in files.iter().filter(|file| !is_cached(file, cached)) {
        download_bytes += file.size;
        held_bytes += held(file)?.min(file.size);
    }
    Ok(Avail::Present {
        download_bytes,
        held: held_bytes,
    })
}

/// [`availability`] when no listing could be read: the verified `cached` files are all there is,
/// so a row whose set they hold whole is present with nothing to fetch and every other row is
/// [`Avail::OfflineUncached`].
pub fn availability_offline<'a>(
    row: impl Into<Files<'a>>,
    cached: &[Entry],
    index: Option<&Path>,
) -> Avail {
    // Every file of a set read from the cache alone is cached, so nothing is left to hold.
    match availability(row, cached, cached, index, &|_| Ok(0)) {
        Ok(avail @ Avail::Present { .. }) => avail,
        Ok(Avail::NotInRepo | Avail::OfflineUncached) | Err(_) => Avail::OfflineUncached,
    }
}

/// The bytes free to this process on the filesystem that holds the cache `root`: the room a
/// download may take. A `root` that is not there yet is read at its nearest existing ancestor,
/// the volume the folder will be made on. A `root` that is a link to nothing, or any link on the
/// way that points nowhere, is refused by name: its parent's figure would be another volume's.
///
/// # Errors
/// [`HfError::Io`] naming the path whose metadata or free bytes could not be read, or the dangling
/// link; [`HfError::Source`] on a platform that cannot read free bytes.
pub fn cache_free_bytes(root: &Path) -> Result<u64, HfError> {
    let mut at = root;
    loop {
        match std::fs::symlink_metadata(at) {
            Ok(link) if link.file_type().is_symlink() && !at.exists() => {
                let target = std::fs::read_link(at)
                    .map_or_else(|_| "?".to_owned(), |target| target.display().to_string());
                return Err(HfError::Io {
                    path: at.display().to_string(),
                    err: std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("a link to {target}, which is not there"),
                    ),
                });
            }
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match at.parent() {
                Some(parent) => at = parent,
                None => break,
            },
            Err(e) => {
                return Err(HfError::Io {
                    path: at.display().to_string(),
                    err: e,
                });
            }
        }
    }
    os::free_bytes(at).map_err(|e| match e {
        os::OsError::Io(err) => HfError::Io {
            path: at.display().to_string(),
            err,
        },
        os::OsError::Unsupported { call } => HfError::Source(format!(
            "{call}: this platform cannot read the cache's free bytes"
        )),
    })
}

/// The variant of `model` one step smaller than `row` on `class`: among the rows an automatic
/// start may take (an automatic format, verified, a known size), the largest one under `row`'s
/// bytes. `None` when `row`'s size is unknown or no row is smaller.
pub fn next_smaller(model: &'static Model, class: CardClass, row: &Row) -> Option<&'static Row> {
    let have = row.bytes?;
    let rows: &'static [Row] = model.rows;
    rows.iter()
        .filter(|r| r.format.automatic() && r.status.is_verified())
        .filter(|r| order(class).contains(&r.format))
        .filter(|r| r.bytes.is_some_and(|bytes| bytes < have))
        .max_by_key(|r| r.bytes)
}

/// The schema a `--plan --json` line names.
pub const PLAN_SCHEMA: &str = "bloomery.plan/1";

/// The seat's answer to a `--plan --json` run, read from its `text` (stdout: the plan's records
/// may share it, so the last line that is a JSON object naming [`PLAN_SCHEMA`] is the answer):
/// the plan, or its refusal. No such line, or one whose fields are not the contract's, is an
/// error naming what was missing.
pub fn read_plan(text: &str) -> Result<Result<Plan, Refusal>, String> {
    let line = text
        .lines()
        .rev()
        .filter(|l| l.starts_with('{'))
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|v| v["schema"] == PLAN_SCHEMA)
        .ok_or_else(|| format!("no line of the output names the schema {PLAN_SCHEMA}"))?;
    if let Some(refused) = line.get("refused") {
        let code = refused["code"]
            .as_str()
            .ok_or("the refusal names no code")?
            .to_owned();
        return Ok(Err(Refusal {
            code,
            need_bytes: refused["need"].as_u64(),
            room_bytes: refused["room"].as_u64(),
            ctx_fits: refused["ctx_fits"].as_u64(),
        }));
    }
    let number = |key: &str| {
        line[key]
            .as_u64()
            .ok_or_else(|| format!("the plan's {key} is not a number"))
    };
    let tiers = match line.get("tiers") {
        None => None,
        Some(t) if t.is_array() => Some(t.clone()),
        Some(_) => return Err("the plan's tiers is not an array".to_owned()),
    };
    // The plan line's `need` is the host's bytes and each card's: their sum is what the plan takes
    // of the memory it is made in. A plan that staged none says null.
    let need_bytes = match line.get("need") {
        None | Some(serde_json::Value::Null) => None,
        Some(need) => {
            let host = need["bytes"]
                .as_u64()
                .ok_or("the plan's need names no host bytes")?;
            let cards = need["cards"]
                .as_array()
                .ok_or("the plan's need names no cards")?
                .iter()
                .map(|card| {
                    card[1]
                        .as_u64()
                        .ok_or("a card of the plan's need names no bytes")
                })
                .sum::<Result<u64, _>>()?;
            Some(host.saturating_add(cards))
        }
    };
    Ok(Ok(Plan {
        place: line["place"]
            .as_str()
            .ok_or("the plan names no place")?
            .to_owned(),
        ctx: number("ctx")?,
        slots: number("slots")?,
        host_bytes: number("host_bytes")?,
        paged_bytes: number("paged")?,
        tiers,
        fit: Fit::Planned,
        need_bytes,
    }))
}

/// The keys a pick and a machine pick share: the row, where it is read from, what is left to
/// download and the plan's place, context, slots, paged bytes and how sure it is.
fn plan_fields(
    row: &Row,
    plan: &Plan,
    download_bytes: u64,
) -> serde_json::Map<String, serde_json::Value> {
    let mut fields = serde_json::Map::new();
    let values = [
        ("variant", serde_json::json!(row.variant)),
        ("source", serde_json::json!(row.hf())),
        ("revision", serde_json::json!(row.revision)),
        ("download", serde_json::json!(download_bytes)),
        ("cached", serde_json::json!(download_bytes == 0)),
        ("place", serde_json::json!(plan.place)),
        ("ctx", serde_json::json!(plan.ctx)),
        ("slots", serde_json::json!(plan.slots)),
        ("paged", serde_json::json!(plan.paged_bytes)),
        ("fit", serde_json::json!(plan.fit.name())),
    ];
    for (key, value) in values {
        fields.insert(key.to_owned(), value);
    }
    if let Some(tiers) = &plan.tiers {
        fields.insert("tiers".to_owned(), tiers.clone());
    }
    fields
}

/// The chosen row as the keys of the JSON contract's `pick` object, its verdicts last. The pick
/// holds in the room now, so its `short` is 0; its `need` is the plan's, where the plan states
/// one, and a plan that spans the cards and the host has no one `room` to name
/// ([`recommend::Judged::starts_now`]).
pub fn pick_fields(picked: &Picked) -> serde_json::Map<String, serde_json::Value> {
    recommend::with_verdicts(
        plan_fields(picked.row, &picked.plan, picked.download_bytes),
        recommend::Judged::starts_now(picked.plan.need_bytes),
        picked.disk_short,
    )
}

/// What a start by name says of a pick the host's memory does not hold whole, before its download
/// begins: the bytes `plan` leaves on the drive. `None` for a plan that pages nothing.
pub fn paged_note(plan: &Plan) -> Option<String> {
    (plan.paged_bytes > 0).then(|| {
        format!(
            "this machine's memory does not hold all of it: {} bytes stay on the drive and are \
             read as it answers, which is slower",
            plan.paged_bytes
        )
    })
}

/// The chosen row as the JSON contract's `pick` object.
pub fn pick_json(picked: &Picked) -> serde_json::Value {
    serde_json::Value::Object(pick_fields(picked))
}

/// One model's entry of the JSON contract: its name and seat, the pick (`null` when nothing
/// holds now), the machine's pick (`null` when nothing holds even the empty machine, or the pick
/// asked only the room now) and every other candidate with its one reason word.
pub fn model_json(model: &Model, outcome: &Outcome) -> serde_json::Value {
    let rejected: Vec<recommend::Rejection<'_>> = outcome
        .rejected
        .iter()
        .map(|r| recommend::Rejection {
            variant: r.row.variant,
            why: r.why.to_string(),
            disk_short: r.why.disk_short(),
        })
        .collect();
    recommend::entry(
        model.name,
        model.seat,
        outcome.picked.as_ref().map(pick_fields),
        outcome
            .machine_picked
            .as_ref()
            .map(recommend::machine_fields),
        &rejected,
    )
}

/// The catalog as `tools/catalog.tsv` holds it: a comment line, a header line, then one
/// tab-separated line per row: the model's name, its aliases (comma-separated, `-` for none), seat
/// and architecture, then the row's variant, format, `--hf` value, revision, bytes (`-` for none),
/// whether it is verified, and the evidence or what is missing.
pub fn print() -> String {
    let mut out = String::from(
        "# the rows of hf::catalog, as `hf::catalog::print` prints them\n\
         name\taliases\tseat\tarch\tvariant\tformat\thf\trevision\tbytes\tverified\tnote\n",
    );
    for model in models() {
        let aliases = if model.aliases.is_empty() {
            "-".to_owned()
        } else {
            model.aliases.join(",")
        };
        for row in model.rows {
            let bytes = row
                .bytes
                .map_or_else(|| "-".to_owned(), |bytes| bytes.to_string());
            out.push_str(&format!(
                "{}\t{aliases}\t{}\t{}\t{}\t{}\t{}\t{}\t{bytes}\t{}\t{}\n",
                model.name,
                model.seat,
                model.arch,
                row.variant,
                row.format.name(),
                row.hf(),
                row.revision,
                row.status.is_verified(),
                row.status.note(),
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARCH_REGISTRY: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/arch-registry.tsv");
    const CATALOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/catalog.tsv");
    const CENSUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/census/stubs.tsv");
    const SEATS: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../gpu-gates/src/bin/shared/serve_seats/mod.rs"
    );
    /// Room for any download.
    const ROOM: u64 = 1_000_000_000_000;

    fn read(path: &str) -> String {
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// A plan that holds at `tier`.
    fn plan(tier: Tier) -> Result<Plan, Refusal> {
        let (host_bytes, paged_bytes) = match tier {
            Tier::Cards => (0, 0),
            Tier::Host => (1, 0),
            Tier::Paged => (1, 1),
        };
        Ok(Plan {
            place: "a".to_owned(),
            ctx: 4096,
            slots: 1,
            host_bytes,
            paged_bytes,
            tiers: None,
            fit: Fit::Planned,
            need_bytes: None,
        })
    }

    /// A plan the seat refuses with `code`, asking `need_bytes`.
    fn refused(code: &str, need_bytes: u64) -> Result<Plan, Refusal> {
        Err(Refusal {
            code: code.to_owned(),
            need_bytes: Some(need_bytes),
            room_bytes: None,
            ctx_fits: None,
        })
    }

    /// One pick of `target` on a machine of `class` with `cache_free_bytes` of cache room, the
    /// listing as `avail` says (a row it does not name is present and cached) and the probe as
    /// `answers` say (a row it does not name is a failure). The outcome, and the variants the
    /// probe was asked about, in the order it was asked.
    fn run(
        target: &str,
        class: CardClass,
        cache_free_bytes: u64,
        avail: &[(&str, Avail)],
        answers: &[(&str, Result<Plan, Refusal>)],
    ) -> (Outcome, Vec<&'static str>) {
        let target = CatalogRef::parse(target).unwrap_or_else(|e| panic!("{target}: {e}"));
        let machine = Machine {
            class,
            card_bytes: ROOM,
            cache_free_bytes,
        };
        let mut probed: Vec<&'static str> = Vec::new();
        let outcome = pick(
            &target,
            &machine,
            &mut |row| {
                avail
                    .iter()
                    .find(|(variant, _)| *variant == row.variant)
                    .map_or(
                        Avail::Present {
                            download_bytes: 0,
                            held: 0,
                        },
                        |&(_, a)| a,
                    )
            },
            &mut |row| {
                probed.push(row.variant);
                answers
                    .iter()
                    .find(|(variant, _)| *variant == row.variant)
                    .map(|(_, answer)| answer.clone())
                    .unwrap_or_else(|| panic!("no probe answer for {}", row.variant))
            },
        );
        // Every candidate is picked or rejected, once, with its word.
        let candidates = target.variant.map_or(target.model.rows.len(), |_| 1);
        let mut seen: Vec<&str> = outcome.rejected.iter().map(|r| r.row.variant).collect();
        seen.extend(outcome.picked.iter().map(|p| p.row.variant));
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), candidates, "{outcome:?}");
        assert_eq!(
            outcome.rejected.len() + usize::from(outcome.picked.is_some()),
            candidates,
            "{outcome:?}"
        );
        (outcome, probed)
    }

    fn picked(outcome: &Outcome) -> Option<&'static str> {
        outcome.picked.as_ref().map(|p| p.row.variant)
    }

    /// Each rejected row as `variant: word`.
    fn rejected(outcome: &Outcome) -> Vec<String> {
        outcome
            .rejected
            .iter()
            .map(|r| format!("{}: {}", r.row.variant, r.why))
            .collect()
    }

    /// A row the seat plans only from its whole files is the word `needs-download` where its probe
    /// says so, not a refusal of the plan: only the Qwen3.8 Flash-Next folders are such rows, and
    /// the pick is the one the plan refusal gave.
    #[test]
    fn a_folder_that_needs_its_data_is_its_own_word() {
        let flash = find("qwen3.8-flash-next").expect("model");
        for row in flash.rows {
            assert_eq!(
                plans_from_header(flash, row),
                row.kind == Kind::Gguf,
                "{}",
                row.variant
            );
        }
        let dense = find("qwen3.8-27b").expect("model");
        assert!(dense.rows.iter().all(|row| plans_from_header(dense, row)));
        let needs = Err(Refusal {
            code: NEEDS_DOWNLOAD.to_owned(),
            need_bytes: None,
            room_bytes: None,
            ctx_fits: None,
        });
        let class = CardClass::Blackwell;
        let answers = [
            ("fp4-local", needs.clone()),
            ("nvfp4", needs),
            ("UD-Q4_K_XL", plan(Tier::Cards)),
            ("UD-Q3_K_XL", plan(Tier::Cards)),
        ];
        let (o, probed) = run("qwen3.8-flash-next", class, ROOM, &[], &answers);
        assert_eq!(probed, ["fp4-local", "nvfp4", "UD-Q4_K_XL"]);
        assert_eq!(picked(&o), Some("UD-Q4_K_XL"));
        assert_eq!(
            rejected(&o),
            [
                "UD-Q3_K_XL: ranked-below",
                "nvfp4: needs-download",
                "fp4-local: needs-download",
                "Q8_0: explicit-only"
            ]
        );
    }

    /// The pick over fixed machines: the fastest tier first, then the best rank. Flash-Next's rows
    /// rank UD-Q4_K_XL, UD-Q3_K_XL, fp4-local, nvfp4 on a GGUF-first class.
    #[test]
    fn the_pick_takes_the_fastest_tier_then_the_best_rank() {
        let class = CardClass::Ampere;
        let name = "qwen3.8-flash-next";
        let no_fit = |need| refused("no-fit", need);

        // A 24 GB card with 256 GB of host memory: nothing holds on the card alone.
        let (o, probed) = run(
            name,
            class,
            ROOM,
            &[],
            &[
                ("UD-Q4_K_XL", plan(Tier::Host)),
                ("UD-Q3_K_XL", plan(Tier::Host)),
                ("fp4-local", no_fit(102_300_000_000)),
                ("nvfp4", no_fit(132_700_000_000)),
            ],
        );
        assert_eq!(probed, ["UD-Q4_K_XL", "UD-Q3_K_XL", "fp4-local", "nvfp4"]);
        assert_eq!(picked(&o), Some("UD-Q4_K_XL"));
        assert_eq!(
            rejected(&o),
            [
                "UD-Q3_K_XL: ranked-below",
                "nvfp4: plan:no-fit",
                "fp4-local: plan:no-fit",
                "Q8_0: explicit-only"
            ]
        );
        assert_eq!(o.least_need_bytes(), Some(102_300_000_000));
        assert_eq!(o.picked.as_ref().map(|p| p.plan.tier()), Some(Tier::Host));

        // A row the cards hold whole beats a better-ranked one that needs the host, and ends the
        // asking: the rows below it are not planned.
        let (o, probed) = run(
            name,
            class,
            ROOM,
            &[],
            &[
                ("UD-Q4_K_XL", plan(Tier::Host)),
                ("UD-Q3_K_XL", plan(Tier::Cards)),
            ],
        );
        assert_eq!(probed, ["UD-Q4_K_XL", "UD-Q3_K_XL"]);
        assert_eq!(picked(&o), Some("UD-Q3_K_XL"));
        assert_eq!(
            rejected(&o),
            [
                "UD-Q4_K_XL: host",
                "nvfp4: ranked-below",
                "fp4-local: ranked-below",
                "Q8_0: explicit-only"
            ]
        );
        // The best-ranked row the cards hold is the only one asked, and asks nothing of the repos
        // of the rows below it.
        let mut listed: Vec<&str> = Vec::new();
        let target = CatalogRef::parse(name).expect("target");
        let machine = Machine {
            class,
            card_bytes: ROOM,
            cache_free_bytes: ROOM,
        };
        let o = pick(
            &target,
            &machine,
            &mut |row| {
                listed.push(row.variant);
                Avail::Present {
                    download_bytes: 0,
                    held: 0,
                }
            },
            &mut |_| plan(Tier::Cards),
        );
        assert_eq!(listed, ["UD-Q4_K_XL"]);
        assert_eq!(picked(&o), Some("UD-Q4_K_XL"));
        assert_eq!(
            rejected(&o),
            [
                "UD-Q3_K_XL: ranked-below",
                "nvfp4: ranked-below",
                "fp4-local: ranked-below",
                "Q8_0: explicit-only"
            ]
        );

        // A row paged from NVMe loses to one the host's memory holds, and wins alone.
        let (o, _) = run(
            name,
            class,
            ROOM,
            &[],
            &[
                ("UD-Q4_K_XL", plan(Tier::Paged)),
                ("UD-Q3_K_XL", plan(Tier::Host)),
                ("fp4-local", no_fit(1)),
                ("nvfp4", no_fit(1)),
            ],
        );
        assert_eq!(picked(&o), Some("UD-Q3_K_XL"));
        assert_eq!(rejected(&o)[0], "UD-Q4_K_XL: paged");
        let (o, _) = run(
            name,
            class,
            ROOM,
            &[],
            &[
                ("UD-Q4_K_XL", plan(Tier::Paged)),
                ("UD-Q3_K_XL", plan(Tier::Paged)),
                ("fp4-local", no_fit(1)),
                ("nvfp4", no_fit(1)),
            ],
        );
        assert_eq!(picked(&o), Some("UD-Q4_K_XL"));
        assert_eq!(rejected(&o)[0], "UD-Q3_K_XL: ranked-below");

        // An 8 GB card with 16 GB of host memory: nothing holds, and the refusal names its need.
        let (o, _) = run(
            "qwen3-30b-a3b-instruct-2507",
            class,
            ROOM,
            &[],
            &[("Q4_K_M", no_fit(18_556_686_752))],
        );
        assert_eq!(picked(&o), None);
        assert_eq!(rejected(&o), ["Q4_K_M: plan:no-fit", "Q8_0: explicit-only"]);
        assert_eq!(o.least_need_bytes(), Some(18_556_686_752));
    }

    /// A row is not asked once it cannot beat the best plan in hand: after a plan the host holds,
    /// the rows whose files are larger than the cards' memory together (which cannot be held by the
    /// cards alone); after a plan paged from NVMe, none (a row the host holds beats it).
    #[test]
    fn a_row_too_large_for_the_cards_is_not_asked_once_the_host_holds_one() {
        let name = "qwen3.8-flash-next";
        let target = CatalogRef::parse(name).expect("target");
        let on = |card_bytes: u64, answers: &[(&str, Result<Plan, Refusal>)]| {
            let machine = Machine {
                class: CardClass::Ampere,
                card_bytes,
                cache_free_bytes: ROOM,
            };
            let mut asked: Vec<&str> = Vec::new();
            let outcome = pick(
                &target,
                &machine,
                &mut |_| Avail::Present {
                    download_bytes: 0,
                    held: 0,
                },
                &mut |row| {
                    asked.push(row.variant);
                    answers
                        .iter()
                        .find(|(variant, _)| *variant == row.variant)
                        .map(|(_, answer)| answer.clone())
                        .unwrap_or_else(|| panic!("no probe answer for {}", row.variant))
                },
            );
            (outcome, asked)
        };
        // 48 GB of cards: every row is larger (the smallest, UD-Q3_K_XL, is 90 GB), so the first
        // plan the host holds is the pick and nothing below it is asked.
        let host = [("UD-Q4_K_XL", plan(Tier::Host))];
        let (o, asked) = on(48_000_000_000, &host);
        assert_eq!(asked, ["UD-Q4_K_XL"]);
        assert_eq!(picked(&o), Some("UD-Q4_K_XL"));
        assert_eq!(
            rejected(&o),
            [
                "UD-Q3_K_XL: ranked-below",
                "nvfp4: ranked-below",
                "fp4-local: ranked-below",
                "Q8_0: explicit-only"
            ]
        );
        // 100 GB of cards: UD-Q3_K_XL (90 GB) may be held by them, so it is asked, and a plan the
        // cards hold ends the asking.
        let both = [
            ("UD-Q4_K_XL", plan(Tier::Host)),
            ("UD-Q3_K_XL", plan(Tier::Cards)),
        ];
        let (o, asked) = on(100_000_000_000, &both);
        assert_eq!(asked, ["UD-Q4_K_XL", "UD-Q3_K_XL"]);
        assert_eq!(picked(&o), Some("UD-Q3_K_XL"));
        assert_eq!(rejected(&o)[0], "UD-Q4_K_XL: host");
        // A plan paged from NVMe is beaten by any row the host holds: the rows are all asked, down
        // to the first the host holds.
        let paged = [
            ("UD-Q4_K_XL", plan(Tier::Paged)),
            ("UD-Q3_K_XL", plan(Tier::Host)),
        ];
        let (o, asked) = on(48_000_000_000, &paged);
        assert_eq!(asked, ["UD-Q4_K_XL", "UD-Q3_K_XL"]);
        assert_eq!(picked(&o), Some("UD-Q3_K_XL"));
        assert_eq!(rejected(&o)[0], "UD-Q4_K_XL: paged");
    }

    /// The card class orders the formats: an FP4 folder first where the build has native FP4
    /// products (a GB10, a discrete 12.0 card), after every GGUF where it has none.
    #[test]
    fn the_card_class_orders_the_formats() {
        // Neither holds on the cards alone, so both are asked, in the class's order.
        let both = [("Q4_K_M", plan(Tier::Host)), ("nvfp4", plan(Tier::Host))];
        for (class, first, probed) in [
            (CardClass::Gb10, "nvfp4", ["nvfp4", "Q4_K_M"]),
            (CardClass::Blackwell, "nvfp4", ["nvfp4", "Q4_K_M"]),
            (CardClass::Ampere, "Q4_K_M", ["Q4_K_M", "nvfp4"]),
        ] {
            let (o, asked) = run("qwen3.8-27b", class, ROOM, &[], &both);
            assert_eq!(asked, probed, "{class:?}");
            assert_eq!(picked(&o), Some(first), "{class:?}");
        }
    }

    /// Every candidate of a pick is the pick or carries one word: a row nobody asked for, a row
    /// the repo cannot give, a row the plan refuses. A row the disk cannot take is no rejection:
    /// it is planned and picked by memory, and says the bytes the volume lacks (PIN(2026-12-08):
    /// it was `disk-short`, a row never planned; `bloomery.recommend/2` keeps memory and disk as
    /// two verdicts). Mutant: `screen` refuses a download past the cache's room again.
    #[test]
    fn every_row_is_picked_or_rejected_by_one_word() {
        let class = CardClass::Ampere;
        let held = [("UD-Q4_K_XL", plan(Tier::Host))];

        // The download is larger than the cache's room: the row is planned all the same, picked,
        // and short by the bytes the volume lacks.
        let short = [(
            "UD-Q4_K_XL",
            Avail::Present {
                download_bytes: 199_707_321_472,
                held: 0,
            },
        )];
        let (o, probed) = run("glm-5.3-flash", class, 100_000_000_000, &short, &held);
        assert_eq!(probed, ["UD-Q4_K_XL"]);
        assert_eq!(picked(&o), Some("UD-Q4_K_XL"));
        assert_eq!(rejected(&o), ["Q8_0: explicit-only"]);
        assert_eq!(
            o.picked.as_ref().map(|p| p.disk_short),
            Some(Some(99_707_321_472))
        );
        // The same row already cached needs no room, and lacks none.
        let (o, _) = run("glm-5.3-flash", class, 0, &[], &held);
        assert_eq!(picked(&o), Some("UD-Q4_K_XL"));
        assert_eq!(o.picked.as_ref().map(|p| p.download_bytes), Some(0));
        assert_eq!(o.picked.as_ref().map(|p| p.disk_short), Some(None));
        // A volume with exactly the bytes lacks none.
        let (o, _) = run("glm-5.3-flash", class, 199_707_321_472, &short, &held);
        assert_eq!(o.picked.as_ref().map(|p| p.disk_short), Some(None));

        // The listing lacks a set, or there is no listing and nothing cached.
        let listing = [
            ("UD-Q4_K_XL", Avail::NotInRepo),
            ("UD-Q3_K_XL", Avail::OfflineUncached),
        ];
        let (o, _) = run(
            "qwen3.8-flash-next",
            class,
            ROOM,
            &listing,
            &[
                ("fp4-local", plan(Tier::Cards)),
                ("nvfp4", plan(Tier::Cards)),
            ],
        );
        assert_eq!(picked(&o), Some("fp4-local"));
        assert_eq!(
            rejected(&o),
            [
                "UD-Q4_K_XL: not-in-repo",
                "UD-Q3_K_XL: offline-uncached",
                "nvfp4: ranked-below",
                "Q8_0: explicit-only"
            ]
        );

        // An unverified row is never taken on its own, and a start that names it takes it.
        let bolt = "nemotron-3.5-bolt-74b-a9b";
        let (o, probed) = run(bolt, class, ROOM, &[], &[]);
        assert!(probed.is_empty());
        assert_eq!(picked(&o), None);
        assert_eq!(rejected(&o), ["24GB: unverified"]);
        let (o, probed) = run(
            &format!("{bolt}:24gb"),
            class,
            ROOM,
            &[],
            &[("24GB", plan(Tier::Cards))],
        );
        assert_eq!(probed, ["24GB"]);
        assert_eq!(picked(&o), Some("24GB"));
        assert!(o.rejected.is_empty());
        assert!(o.picked.is_some_and(|p| !p.row.status.is_verified()));

        // An explicit-only format likewise.
        let (o, probed) = run(
            "qwen3.8-flash-next:q8_0",
            class,
            ROOM,
            &[],
            &[("Q8_0", plan(Tier::Host))],
        );
        assert_eq!(probed, ["Q8_0"]);
        assert_eq!(picked(&o), Some("Q8_0"));
    }

    /// A target is a model's name, alias or seat word and optionally one of its variants; an
    /// unknown name or variant is refused listing the known ones.
    #[test]
    fn a_target_parses_by_name_alias_seat_word_and_variant() {
        let by = |s: &str| CatalogRef::parse(s).unwrap_or_else(|e| panic!("{s}: {e}"));
        let glm = by("glm-5.3-flash");
        assert_eq!((glm.model.name, glm.variant), ("glm-5.3-flash", None));
        for same in ["GLM-5.3-Flash", "glm", "GLM"] {
            assert_eq!(by(same), glm, "{same}");
        }
        // A seat word that serves several models is the default one's.
        assert_eq!(by("qwen3").model.name, "qwen3-30b-a3b-instruct-2507");
        assert_eq!(by("minimaxm3").model.name, "minimax-m3.1-flash");
        let q = by("Qwen3.8-Flash-Next:ud-q3_k_xl");
        assert_eq!(
            (q.model.name, q.variant),
            ("qwen3.8-flash-next", Some("UD-Q3_K_XL"))
        );
        assert_eq!(q.to_string(), "qwen3.8-flash-next:UD-Q3_K_XL");

        // A model beside a seat's default is named by its own name; the seat word stays the default's.
        for (name, seat, word) in [
            ("glm-5.4", "glmloop", "glm-5.4"),
            ("ling-3.3-flash", "ling33", "ling-3.3-flash"),
            ("qwen4-35b-a3b", "qwen38", "qwen3.8-flash-next"),
            ("mistral-5-nano", "mistral5", "mistral-5-nano"),
            ("muse-glimmer-1.5", "glimmer", "muse-glimmer-1.5-30b"),
            ("hy4.1-flash", "hy4", "hy4.1-flash"),
            ("hy4-flash", "hy4", "hy4.1-flash"),
            ("amazon-ergo", "ergo", "amazon-ergo"),
        ] {
            assert_eq!(by(name).model.seat, seat, "{name}");
            assert_eq!(by(seat).model.name, word, "{seat}");
        }
        let glm54 = by("GLM-5.4:iq2_xxs-q3_k");
        assert_eq!(glm54.to_string(), "glm-5.4:IQ2_XXS-Q3_K");
        let ling = by("Ling-3.3-flash:iq2_xxs-q3_k");
        assert_eq!(ling.to_string(), "ling-3.3-flash:IQ2_XXS-Q3_K");

        let e = CatalogRef::parse("qwen9")
            .expect_err("unknown name")
            .to_string();
        for model in models() {
            assert!(e.contains(model.name), "{e}");
        }
        let e = CatalogRef::parse("glm:nope")
            .expect_err("unknown variant")
            .to_string();
        assert!(e.contains("UD-Q4_K_XL") && e.contains("Q8_0"), "{e}");
        for empty in ["", ":Q4_K_M", "glm:"] {
            assert!(
                matches!(CatalogRef::parse(empty), Err(CatalogError::Empty(_))),
                "{empty:?}"
            );
        }
    }

    /// A name or alias is one model's, and a seat word is the alias of exactly one model of the
    /// seat, so `--model <seat word>` resolves to one model.
    #[test]
    fn a_name_is_one_model_and_a_seat_word_names_its_default() {
        let mut spellings: Vec<String> = Vec::new();
        for model in models() {
            assert_eq!(
                model.name,
                model.name.to_ascii_lowercase(),
                "{}",
                model.name
            );
            spellings.push(model.name.to_owned());
            spellings.extend(model.aliases.iter().map(|a| a.to_ascii_lowercase()));
        }
        let total = spellings.len();
        spellings.sort_unstable();
        spellings.dedup();
        assert_eq!(spellings.len(), total, "a name or alias is two models'");
        for model in models() {
            let defaults: Vec<&str> = models()
                .iter()
                .filter(|m| m.seat == model.seat && m.aliases.contains(&model.seat))
                .map(|m| m.name)
                .collect();
            assert_eq!(defaults.len(), 1, "seat {}: {defaults:?}", model.seat);
        }
    }

    /// A verified row is pinned to a full commit; every row spells a repo `--hf` takes, a GGUF
    /// row's variant is its quant tag, and a model's variants are distinct.
    #[test]
    fn a_verified_row_is_pinned_and_every_row_spells_a_repo() {
        for model in models() {
            assert!(!model.rows.is_empty(), "{} has no row", model.name);
            let mut variants: Vec<String> = Vec::new();
            for row in model.rows {
                let at = format!("{} {}", model.name, row.variant);
                variants.push(row.variant.to_ascii_lowercase());
                if row.status.is_verified() {
                    let full = row.revision.len() == 40
                        && row
                            .revision
                            .bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
                    assert!(full, "{at}: a verified row pins a full commit");
                }
                assert!(!row.status.note().is_empty(), "{at}: no note");
                let parsed =
                    crate::RepoRef::parse(&row.hf()).unwrap_or_else(|e| panic!("{at}: {e}"));
                let quant = (row.kind == Kind::Gguf).then_some(row.variant);
                assert_eq!(parsed.quant.as_deref(), quant, "{at}");
            }
            let total = variants.len();
            variants.sort_unstable();
            variants.dedup();
            assert_eq!(variants.len(), total, "{}: a variant twice", model.name);
        }
    }

    /// Each class orders exactly the automatic formats, once each: a format missing from the order
    /// would never rank.
    #[test]
    fn every_class_orders_exactly_the_automatic_formats() {
        for class in [CardClass::Ampere, CardClass::Blackwell, CardClass::Gb10] {
            let formats = order(class);
            for format in Format::ALL {
                let places = formats.iter().filter(|f| **f == format).count();
                assert_eq!(
                    places,
                    usize::from(format.automatic()),
                    "{class:?} {format:?}"
                );
            }
        }
    }

    /// `tools/catalog.tsv` is the catalog's print.
    #[test]
    fn the_committed_print_is_the_catalog() {
        assert_eq!(
            read(CATALOG),
            print(),
            "tools/catalog.tsv is not the catalog's print; replace it with `hf::catalog::print()`"
        );
    }

    /// Every row names an architecture `tools/arch-registry.tsv` holds and a seat the serve binary's
    /// seat table has a word for.
    #[test]
    fn every_row_names_a_registry_architecture_and_a_served_seat() {
        let registry = read(ARCH_REGISTRY);
        let archs: Vec<&str> = registry
            .lines()
            .filter(|line| !line.starts_with('#'))
            .skip(1)
            .filter_map(|line| line.split('\t').next())
            .flat_map(|names| names.split(','))
            .collect();
        let seats = read(SEATS);
        // A seat's word is the first string literal of its `seat!(` row in the seat table.
        let words: Vec<&str> = seats
            .split("seat!(")
            .skip(1)
            .filter_map(|row| row.split('"').nth(1))
            .collect();
        assert!(!words.is_empty(), "{SEATS}: no seat! row");
        for model in models() {
            assert!(
                archs.contains(&model.arch),
                "{}: {} is not in tools/arch-registry.tsv",
                model.name,
                model.arch
            );
            assert!(
                words.contains(&model.seat),
                "{}: {} is not a --model word of the serve seat table",
                model.name,
                model.seat
            );
        }
    }

    /// A GGUF row that the type census pins carries the census's revision and the sum of its set's
    /// shards.
    #[test]
    fn the_census_backed_rows_carry_its_revision_and_bytes() {
        let census = read(CENSUS);
        let lines: Vec<Vec<&str>> = census
            .lines()
            .skip(1)
            .map(|line| line.split('\t').collect())
            .collect();
        let mut backed = 0;
        for model in models() {
            for row in model.rows.iter().filter(|r| r.kind == Kind::Gguf) {
                let at = format!("{} {}", model.name, row.variant);
                // The set of the row: its name ends in the quant tag, a draft's sets left out.
                let shards: Vec<&Vec<&str>> = lines
                    .iter()
                    .filter(|f| format!("{}/{}", f[0], f[1]) == row.repo)
                    .filter(|f| {
                        let set = f[3];
                        let draft = ["mtp-", "dflash-", "eagle3-", "dspark-"]
                            .iter()
                            .any(|p| set.starts_with(p));
                        !draft && set.ends_with(&format!("-{}", row.variant))
                    })
                    .collect();
                if shards.is_empty() {
                    continue;
                }
                backed += 1;
                let mut sets: Vec<&str> = shards.iter().map(|f| f[3]).collect();
                sets.sort_unstable();
                sets.dedup();
                assert_eq!(sets.len(), 1, "{at}: the census has {sets:?}");
                assert!(
                    shards.iter().all(|f| f[2] == row.revision),
                    "{at}: revision"
                );
                let bytes: u64 = shards
                    .iter()
                    .map(|f| f[5].parse::<u64>().unwrap_or_else(|e| panic!("{at}: {e}")))
                    .sum();
                assert_eq!(row.bytes, Some(bytes), "{at}: bytes");
            }
        }
        assert!(backed >= 10, "only {backed} rows are held to the census");
    }

    /// A listing entry of `size` bytes whose digest is `digest`.
    fn entry(path: &str, size: u64, digest: &str) -> Entry {
        Entry {
            path: path.to_owned(),
            size,
            check: crate::Check::Sha256,
            digest: digest.to_owned(),
        }
    }

    fn row_of(model: &str, variant: &str) -> &'static Row {
        find(model)
            .unwrap_or_else(|e| panic!("{model}: {e}"))
            .row(variant)
            .unwrap_or_else(|| panic!("{model} has no {variant}"))
    }

    /// GLM-5.4's start on two small machines. A volume of 100 GB is refused before a byte is
    /// fetched, with the bytes it lacks. A host of 64 GB plans it on the NVMe tier, so the start
    /// goes on, and says before the download how much is read from the drive.
    #[test]
    fn glm_5_4_on_a_small_volume_is_refused_and_on_a_small_host_says_what_it_pages() {
        const DOWNLOAD: u64 = 240_252_006_112;
        let variant = "IQ2_XXS-Q3_K";
        assert_eq!(row_of("glm-5.4", variant).bytes, Some(DOWNLOAD));
        let absent = Avail::Present {
            download_bytes: DOWNLOAD,
            held: 0,
        };
        // The plan of a room of 60 GiB, as the seat printed it for this file on an RTX 5090.
        let paged = Plan {
            host_bytes: 212_619_264_000,
            paged_bytes: 209_728_831_488,
            ..plan(Tier::Paged).expect("a plan")
        };
        let on = |free: u64| {
            let (o, _) = run(
                "glm-5.4",
                CardClass::Blackwell,
                free,
                &[(variant, absent)],
                &[(variant, Ok(paged.clone()))],
            );
            o.picked.expect("the one row is the pick")
        };
        let small = on(100_000_000_000);
        assert_eq!(
            recommend::disk_refusal(
                "glm-5.4",
                small.row.variant,
                small.disk_short,
                100_000_000_000,
                Path::new("/m")
            )
            .as_deref(),
            Some(
                "glm-5.4: IQ2_XXS-Q3_K has 240252006112 bytes left to write; the models volume /m \
                 has 100000000000 bytes free, 140252006112 bytes short. Free 140252006112 bytes \
                 there, or set BLOOMERY_CACHE to a larger drive"
            )
        );
        let held = on(ROOM);
        assert_eq!(held.disk_short, None);
        assert_eq!(
            paged_note(&held.plan).as_deref(),
            Some(
                "this machine's memory does not hold all of it: 209728831488 bytes stay on the \
                 drive and are read as it answers, which is slower"
            )
        );
        for tier in [Tier::Cards, Tier::Host] {
            assert_eq!(paged_note(&plan(tier).expect("a plan")), None);
        }
    }

    /// Mistral 5 Nano's repo is a consolidated folder: the row's files are its shards, its index,
    /// `params.json` and `tekken.json`, and their sizes add up to the row's bytes.
    #[test]
    fn the_mistral_5_nano_row_is_its_consolidated_folder() {
        let row = row_of("mistral-5-nano", "mxfp4");
        // The repo's listing at the row's revision.
        let listed: Vec<Entry> = [
            (".gitattributes", 1_567),
            ("LICENSE.md", 3_010),
            ("README.md", 15_310),
            ("consolidated-00001-of-00004.safetensors", 19_998_636_842),
            ("consolidated-00002-of-00004.safetensors", 19_978_548_978),
            ("consolidated-00003-of-00004.safetensors", 19_998_712_196),
            ("consolidated-00004-of-00004.safetensors", 3_314_684_526),
            ("consolidated.safetensors.index.json", 5_169_469),
            ("params.json", 3_908),
            ("tekken.json", 33_528_416),
        ]
        .map(|(path, size)| entry(path, size, "d"))
        .into();
        assert_eq!(
            row_files(row, &listed, None).unwrap().unwrap(),
            &listed[3..]
        );
        let whole = |cached: &[Entry]| {
            availability(row, &listed, cached, None, &|_| Ok(0)).expect("the listing")
        };
        assert_eq!(
            whole(&[]),
            Avail::Present {
                download_bytes: row.bytes.expect("the row's bytes"),
                held: 0
            }
        );
    }

    /// Inkling 2 Mini's start serves the recall draft: the seat that serves the architecture takes
    /// the model, and the row's files are the one GGUF the maintainers run, in the listing of the
    /// commit the row pins. The repo lists a DSpark draft and a projector beside it; a start that
    /// fetched either would put a `dspark-*.gguf` beside the model, and the DSpark draft takes the
    /// recall draft's place (thinking-on requests only).
    #[test]
    fn the_inkling_row_fetches_the_maintainers_file_alone() {
        const LISTING: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/unsloth-inkling-2-mini-gguf.json"
        );
        // The sha256 of the file on the maintainers' two machines.
        const SHA256: &str = "e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15";
        let model = find("inkling-2-mini").unwrap_or_else(|e| panic!("inkling-2-mini: {e}"));
        assert_eq!(
            (model.seat, model.arch, model.aliases),
            ("inkling2", "inkling2", &["inkling2"][..])
        );
        let row = row_of("inkling-2-mini", "UD-Q4_K_XL");
        let entries = crate::listing(row.repo, &read(LISTING)).expect("the commit's listing");
        assert!(
            entries.iter().any(|e| e.name().starts_with("dspark-")),
            "the listing holds the repo's DSpark draft"
        );
        let files = row_files(row, &entries, None)
            .expect("the set")
            .expect("the listing holds the row's set");
        let [file] = files.as_slice() else {
            panic!("the row's files: {files:?}");
        };
        assert_eq!(file.path, "Inkling-2-Mini-UD-Q4_K_XL.gguf");
        assert_eq!(
            (file.check, file.digest.as_str()),
            (crate::Check::Sha256, SHA256)
        );
        assert_eq!(Some(file.size), row.bytes);
    }

    /// A row's files are the listing's set it names, the bytes still to fetch are the files the
    /// cache does not hold by path, size and digest, a listing without the set is `NotInRepo`,
    /// and offline only a whole verified set is present.
    #[test]
    fn availability_reads_the_listing_and_the_cache() {
        let row = row_of("qwen3", "Q4_K_M");
        let listed = [
            entry("Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 100, "aa"),
            entry("Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf", 200, "bb"),
            entry("README.md", 5, "cc"),
        ];
        assert_eq!(
            availability(row, &listed, &[], None, &|_| Ok(0)).expect("listed"),
            Avail::Present {
                download_bytes: 100,
                held: 0
            }
        );
        let cached = [entry("Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 100, "aa")];
        assert_eq!(
            availability(row, &listed, &cached, None, &|_| Ok(0)).expect("cached"),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
        let moved = [entry("Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 100, "zz")];
        assert_eq!(
            availability(row, &listed, &moved, None, &|_| Ok(0)).expect("a moved file"),
            Avail::Present {
                download_bytes: 100,
                held: 0
            },
            "a cached file whose digest is not the listing's is fetched again"
        );
        assert_eq!(
            availability(row, &listed[1..], &[], None, &|_| Ok(0)).expect("no such set"),
            Avail::NotInRepo
        );
        assert_eq!(
            availability_offline(row, &cached, None),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
        assert_eq!(availability_offline(row, &[], None), Avail::OfflineUncached);

        let folder = row_of("qwen3.8-flash-next", "nvfp4");
        let checkpoint = [
            entry("model.safetensors.index.json", 10, "i"),
            entry("model-00001-of-00002.safetensors", 1000, "s1"),
            entry("model-00002-of-00002.safetensors", 2000, "s2"),
            entry("config.json", 3, "c"),
            entry("sub/other.json", 4, "o"),
        ];
        assert_eq!(
            availability(folder, &checkpoint, &checkpoint[..2], None, &|_| Ok(0)).expect("folder"),
            Avail::Present {
                download_bytes: 2003,
                held: 0
            }
        );
        assert_eq!(
            availability(folder, &listed, &[], None, &|_| Ok(0)).expect("a repo with no index"),
            Avail::NotInRepo
        );
    }

    /// What the volume holds of a file still to fetch is counted beside the download, capped at
    /// the file's size, and a file the cache holds verified is neither. An unreadable file is the
    /// error. Mutant: the held bytes read from the verified files, or not capped.
    #[test]
    fn availability_counts_what_the_volume_holds_of_the_files_to_fetch() {
        let row = row_of("qwen3", "Q4_K_M");
        let listed = [
            entry("Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 100, "aa"),
            entry("README.md", 5, "cc"),
        ];
        let part = |file: &Entry| Ok(if file.size == 100 { 38 } else { 0 });
        assert_eq!(
            availability(row, &listed, &[], None, &part).expect("a part"),
            Avail::Present {
                download_bytes: 100,
                held: 38
            }
        );
        assert_eq!(
            availability(row, &listed, &[], None, &|_| Ok(u64::MAX)).expect("more than the file"),
            Avail::Present {
                download_bytes: 100,
                held: 100
            }
        );
        let cached = [entry("Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 100, "aa")];
        assert_eq!(
            availability(row, &listed, &cached, None, &|_| Ok(7)).expect("cached"),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
        let broken = |_: &Entry| Err(HfError::Source("a volume that cannot be read".to_owned()));
        availability(row, &listed, &[], None, &broken).expect_err("an unreadable file is named");
    }

    /// The free bytes are the folder's volume, a folder not made yet is its nearest ancestor's,
    /// and a link to nothing is refused by name: its parent's figure would be another volume's.
    /// Mutant: the dangling link measured at its parent.
    #[cfg(unix)]
    #[test]
    fn the_cache_volume_is_read_where_the_folder_is_or_will_be() {
        let dir = crate::fetch::tests::scratch("catalog-volume");
        std::fs::create_dir_all(&dir).expect("dir");
        let here = cache_free_bytes(&dir).expect("a folder that is there");
        let later = cache_free_bytes(&dir.join("not/made/yet")).expect("its nearest ancestor");
        assert!(here > 0 && later > 0, "{here} {later}");
        let link = dir.join("models");
        std::os::unix::fs::symlink(dir.join("gone"), &link).expect("link");
        let error = cache_free_bytes(&link).expect_err("a link to nothing");
        let said = error.to_string();
        assert!(said.contains("models") && said.contains("gone"), "{said}");
        cache_free_bytes(&link.join("below")).expect_err("a folder below a link to nothing");
        std::fs::create_dir_all(dir.join("gone")).expect("target");
        cache_free_bytes(&link).expect("the link's target is there now");
    }

    #[test]
    fn availability_uses_the_cached_checkpoint_manifest() {
        let dir = crate::fetch::tests::scratch("catalog-manifest");
        let index = dir.join(safetensors::Folder::INDEX);
        std::fs::write(
            &index,
            r#"{"weight_map":{"a":"weights/a.safetensors","b":"weights/b.safetensors"}}"#,
        )
        .unwrap();
        let row = row_of("qwen3.8-flash-next", "nvfp4");
        let listed = [
            entry(safetensors::Folder::INDEX, 80, "i"),
            entry("weights/a.safetensors", 100, "a"),
            entry("weights/b.safetensors", 200, "b"),
            entry("config.json", 2, "c"),
            entry("chat_template.jinja", 10, "t"),
            entry("consolidated.safetensors", 900, "unused"),
            entry("extra/unused.safetensors", 800, "unused2"),
        ];
        let cached = &listed[..5];
        assert_eq!(
            availability(row, &listed, cached, Some(&index), &|_| Ok(0)).unwrap(),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
        assert_eq!(
            row_files(row, &listed, Some(&index)).unwrap().unwrap(),
            cached
        );
        assert_eq!(
            availability(row, &listed, cached, None, &|_| Ok(0)).unwrap(),
            Avail::Present {
                download_bytes: 1700,
                held: 0
            }
        );
        assert_eq!(
            availability(row, &listed, &cached[..4], Some(&index), &|_| Ok(0)).unwrap(),
            Avail::Present {
                download_bytes: 10,
                held: 0
            }
        );
        assert_eq!(
            availability_offline(row, cached, Some(&index)),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
        let err = availability(row, &listed[..2], cached, Some(&index), &|_| Ok(0)).unwrap_err();
        assert!(matches!(err, HfError::NoFile { .. }), "{err}");
        assert_eq!(
            availability_offline(row, &cached[..2], Some(&index)),
            Avail::OfflineUncached
        );
        std::fs::write(&index, "not JSON").unwrap();
        assert!(matches!(
            availability(row, &listed, cached, Some(&index), &|_| Ok(0)),
            Err(HfError::Listing { .. })
        ));
    }

    /// The next smaller variant is the largest verified automatic row under the row's bytes that
    /// the class ranks; an explicit-only or unverified row is never one, and the smallest row has
    /// none.
    #[test]
    fn the_next_smaller_variant_is_the_largest_one_under_the_row() {
        let model = find("qwen3.8-flash-next").expect("model");
        let q4 = model.row("UD-Q4_K_XL").expect("row");
        let q3 = model.row("UD-Q3_K_XL").expect("row");
        let nvfp4 = model.row("nvfp4").expect("row");
        let local = model.row("fp4-local").expect("row");
        let q8 = model.row("Q8_0").expect("row");
        assert_eq!(next_smaller(model, CardClass::Ampere, nvfp4), Some(q4));
        assert_eq!(next_smaller(model, CardClass::Ampere, q4), Some(local));
        assert_eq!(next_smaller(model, CardClass::Ampere, local), Some(q3));
        assert_eq!(next_smaller(model, CardClass::Ampere, q3), None);
        assert_eq!(
            next_smaller(model, CardClass::Ampere, q8),
            Some(nvfp4),
            "the explicit-only row's next smaller is the largest automatic row"
        );
    }

    /// `--plan --json`'s answer is the last schema line of the output, whatever record lines
    /// share it; a refusal carries its code and need; a line that is not the contract's is named.
    #[test]
    fn a_plan_line_is_read_from_the_output() {
        let out = [
            "plan a card=A6000 ctx_max=4096",
            r#"{"schema":"bloomery.event/1","event":"error"}"#,
            r#"{"schema":"bloomery.plan/1","seat":"glm","place":"a","place_why":"w","ctx":8192,"ctx_rule":"fitted","slots":2,"limit":16384,"host_bytes":5,"paged":3,"need":null}"#,
        ]
        .join("\n");
        assert_eq!(
            read_plan(&out).expect("a plan"),
            Ok(Plan {
                place: "a".to_owned(),
                ctx: 8192,
                slots: 2,
                host_bytes: 5,
                paged_bytes: 3,
                tiers: None,
                fit: Fit::Planned,
                need_bytes: None,
            })
        );
        let refused =
            r#"{"schema":"bloomery.plan/1","refused":{"code":"no-fit","message":"m","need":77}}"#;
        assert_eq!(
            read_plan(refused).expect("a refusal"),
            Err(Refusal {
                code: "no-fit".to_owned(),
                need_bytes: Some(77),
                room_bytes: None,
                ctx_fits: None,
            })
        );
        // The seat's tiers pass through as written; tiers that are not an array are named.
        let tiered = r#"{"schema":"bloomery.plan/1","place":"a","ctx":8192,"slots":1,"host_bytes":0,"paged":0,"tiers":[{"tier":"card","device":"GPU0","bytes":9,"kv":4,"experts":128}]}"#;
        let got = read_plan(tiered).expect("a plan").expect("held");
        assert_eq!(
            got.tiers,
            Some(
                serde_json::json!([{"tier":"card","device":"GPU0","bytes":9,"kv":4,"experts":128}])
            )
        );
        let e = read_plan(&tiered.replace(
            r#""tiers":[{"tier":"card","device":"GPU0","bytes":9,"kv":4,"experts":128}]"#,
            r#""tiers":"card""#,
        ))
        .expect_err("tiers that are no array");
        assert!(e.contains("tiers"), "{e}");
        let e = read_plan("plan a\nnot json").expect_err("no schema line");
        assert!(e.contains(PLAN_SCHEMA), "{e}");
        let e = read_plan(r#"{"schema":"bloomery.plan/1","place":"a","ctx":1}"#)
            .expect_err("a plan without its slots");
        assert!(e.contains("slots"), "{e}");
    }

    /// The model's JSON entry names the pick with its fit and every rejection with its word.
    #[test]
    fn a_model_entry_names_the_pick_and_each_rejection() {
        let model = find("qwen3.8-flash-next").expect("model");
        let q4 = model.row("UD-Q4_K_XL").expect("row");
        let q3 = model.row("UD-Q3_K_XL").expect("row");
        let outcome = Outcome {
            picked: Some(Picked {
                row: q4,
                plan: plan(Tier::Cards).expect("held"),
                download_bytes: 0,
                disk_short: None,
            }),
            machine_picked: None,
            rejected: vec![Rejected {
                row: q3,
                why: Reason::RankedBelow,
            }],
        };
        let v = model_json(model, &outcome);
        assert_eq!(v["name"], "qwen3.8-flash-next");
        assert_eq!(v["seat"], "qwen38");
        assert_eq!(v["pick"]["variant"], "UD-Q4_K_XL");
        assert_eq!(v["pick"]["source"], q4.hf());
        assert_eq!(v["pick"]["cached"], true);
        assert_eq!(v["pick"]["fit"], "planned");
        assert_eq!(v["rejected"][0]["variant"], "UD-Q3_K_XL");
        assert_eq!(v["rejected"][0]["why"], "ranked-below");
        assert!(
            v["pick"].get("tiers").is_none(),
            "a plan that stated no tiers leaves the key out: {v}"
        );
        let tiers = serde_json::json!([{"tier":"card","device":"GPU0","bytes":9,"kv":4}]);
        let tiered = Outcome {
            picked: Some(Picked {
                row: q4,
                plan: Plan {
                    tiers: Some(tiers.clone()),
                    ..plan(Tier::Cards).expect("held")
                },
                download_bytes: 0,
                disk_short: None,
            }),
            machine_picked: None,
            rejected: Vec::new(),
        };
        assert_eq!(model_json(model, &tiered)["pick"]["tiers"], tiers);
        let none = Outcome {
            picked: None,
            machine_picked: None,
            rejected: Vec::new(),
        };
        assert!(model_json(model, &none)["pick"].is_null());
    }

    /// Every target of the catalog, a model bare and by each of its variants.
    fn targets() -> Vec<(String, CatalogRef)> {
        models()
            .iter()
            .flat_map(|model| {
                std::iter::once(CatalogRef {
                    model,
                    variant: None,
                })
                .chain(model.rows.iter().map(move |row| CatalogRef {
                    model,
                    variant: Some(row.variant),
                }))
            })
            .map(|target| (target.to_string(), target))
            .collect()
    }

    /// A target whose pick asks one row ([`sole`]) decides what [`pick`] decides with that row's
    /// set whole in the cache: the plan fills its fields or refuses it, whatever the card class,
    /// and no other row is asked. A target that asks several rows, or none, has no sole row.
    #[test]
    fn a_sole_row_is_what_the_pick_decides_without_a_plan() {
        let mut sole_targets = 0;
        for (name, target) in targets() {
            let asked: Vec<&Row> = target
                .model
                .rows
                .iter()
                .filter(|row| target.variant.is_none_or(|variant| row.variant == variant))
                .filter(|row| policy(row, target.variant.is_some()).is_ok())
                .collect();
            let Some(only) = sole(&target) else {
                assert_ne!(asked.len(), 1, "{name}: one row is asked and none is sole");
                continue;
            };
            sole_targets += 1;
            assert_eq!(asked, [only.row], "{name}");
            for class in [CardClass::Ampere, CardClass::Blackwell, CardClass::Gb10] {
                let held = plan(Tier::Cards).expect("held");
                let (outcome, probed) = run(
                    &name,
                    class,
                    ROOM,
                    &[],
                    &[(only.row.variant, Ok(held.clone()))],
                );
                assert_eq!(outcome, only.planned(held), "{name} on {class:?}");
                assert_eq!(
                    probed,
                    [only.row.variant],
                    "{name}: only the sole row is asked"
                );
                let refusal = Refusal {
                    code: "no-fit".to_owned(),
                    need_bytes: Some(7),
                    room_bytes: None,
                    ctx_fits: None,
                };
                let (outcome, _) = run(
                    &name,
                    class,
                    ROOM,
                    &[],
                    &[(only.row.variant, Err(refusal.clone()))],
                );
                assert_eq!(outcome, only.refused(refusal), "{name} on {class:?}");
            }
        }
        // The catalog has such targets (a variant named, a model of one row, a model whose other
        // rows are explicit-only) and targets without one (a model of several automatic rows).
        assert!(sole_targets > 0);
        assert!(sole_targets < targets().len());
        let inkling = CatalogRef::parse("inkling-2-mini").expect("model");
        assert_eq!(
            sole(&inkling).map(|s| s.row.variant),
            Some("UD-Q4_K_XL"),
            "a model of one row is its own sole row"
        );
    }
}
