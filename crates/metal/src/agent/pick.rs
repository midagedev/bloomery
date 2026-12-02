//! The pick of a start by name on a Mac: the row of a model that holds in this Mac's unified memory.
//!
//! The vocabulary is the CUDA server's ([`hf::catalog`]): a rejected row's one word is a
//! [`Reason`], a plan's confidence a [`Fit`], what the hub and the cache hold of a row a
//! [`Listed`] (which also carries the set's bytes), and the JSON documents carry the same keys
//! (`machine`, `models`, `pick`, `rejected`). The rule differs by one fact: a Mac has one pool of
//! memory, so a row either holds or does not, and the first row of the rank order that holds
//! wins. The rows of a model are in rank order, fastest first.
//!
//! Every row the pick asks about is planned from its header (`fit: planned`, [`super::fit`]): the
//! cache's own file when it holds the set whole, else a header-only copy read from the hub by
//! range. A row whose header cannot be read is rejected as `plan:header`, with the cause on stderr.
//! A folder whose plan reads tensor data ([`super::rows::WHOLE_FILES`]) has no header-only plan:
//! with its set not whole in the cache it is decided from its bytes alone (`fit: estimate`,
//! [`estimate`]), and the start plans the folder once it is downloaded.

use std::path::PathBuf;

use bloomery_placement::placement::devices::DeviceInfo;
use hf::catalog::{Avail, CatalogError, Files, Fit, Kind, Reason, Status};
use serde_json::{Map, Value, json};
use serve::exit::Code;

use super::fit::Unfit;

/// The placement word every Mac pick and `ready` event carries: the model's bytes sit in the
/// device's working set, which is the host's memory.
pub const PLACE: &str = "unified";

/// The class word of the machine block.
pub const CLASS: &str = "apple";

/// The revision a row is read at: the repo's `main` branch.
pub const REVISION: &str = "main";

/// One file of a repo a model can start from.
#[derive(Debug, PartialEq, Eq)]
pub struct Row {
    /// The quant tag of a GGUF set (`--hf <repo>:<variant>`), or the folder's short name.
    pub variant: &'static str,
    pub kind: Kind,
    /// The Hugging Face repo, `<owner>/<name>`.
    pub repo: &'static str,
    /// The bytes of the row's files in the repo's listing when the table was written; the listing
    /// replaces them.
    pub bytes: u64,
    pub status: Status,
}

impl Row {
    /// Whether the seat plans this row from a header-only copy of its files; a folder in
    /// [`super::rows::WHOLE_FILES`] is planned only from its whole files.
    #[must_use]
    pub fn plans_from_header(&self) -> bool {
        !(self.kind == Kind::Folder && super::rows::WHOLE_FILES.contains(&self.repo))
    }

    /// What names this row's files in its repo, as the hub's helpers read it.
    #[must_use]
    pub fn files(&self) -> Files<'_> {
        Files {
            kind: self.kind,
            repo: self.repo,
            variant: self.variant,
        }
    }

    /// The `--hf` value that names this row's files.
    #[must_use]
    pub fn hf(&self) -> String {
        match self.kind {
            Kind::Gguf => format!("{}:{}", self.repo, self.variant),
            Kind::Folder => self.repo.to_owned(),
        }
    }
}

/// A model the Mac server starts by name and the rows it can start from, fastest first.
#[derive(Debug, PartialEq, Eq)]
pub struct Model {
    /// The catalog key, lowercase: the name the CUDA server's catalog gives the same model.
    pub name: &'static str,
    /// Other spellings.
    pub aliases: &'static [&'static str],
    pub rows: &'static [Row],
}

impl Model {
    /// The row named `variant`, ignoring ASCII case.
    #[must_use]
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

/// Every model the Mac server starts by name.
#[must_use]
pub fn models() -> &'static [Model] {
    super::rows::MODELS
}

/// A model and, when the target names one, its variant: `NAME` or `NAME:VARIANT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub model: &'static Model,
    /// The row's own spelling of the variant the target named.
    pub variant: Option<&'static str>,
}

impl Target {
    /// `NAME[:VARIANT]` where NAME is a model's name or alias and VARIANT one of its rows, each
    /// ignoring ASCII case. An unknown name or variant is refused listing the known ones.
    pub fn parse(s: &str) -> Result<Target, CatalogError> {
        let (name, variant) = match s.split_once(':') {
            Some((name, variant)) => (name, Some(variant)),
            None => (s, None),
        };
        if name.is_empty() || variant == Some("") {
            return Err(CatalogError::Empty(s.to_owned()));
        }
        let model = models()
            .iter()
            .find(|model| model.answers_to(name))
            .ok_or_else(|| CatalogError::UnknownModel {
                name: name.to_owned(),
                names: models().iter().map(|model| model.name).collect(),
            })?;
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
        Ok(Target { model, variant })
    }
}

impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.variant {
            Some(variant) => write!(f, "{}:{variant}", self.model.name),
            None => f.write_str(self.model.name),
        }
    }
}

/// What a pick reads of the machine, and what the `machine` object of the JSON contract says.
#[derive(Clone, Debug)]
pub struct Machine {
    /// The Metal devices. Each is integrated: its memory is the host's.
    pub cards: Vec<DeviceInfo>,
    /// The host's available memory now.
    pub host_room: u64,
    pub cache_root: PathBuf,
    /// The bytes free to this process on the cache's filesystem.
    pub cache_free: u64,
}

impl Machine {
    /// The bytes a load may take: the largest free figure among the devices. A device's free
    /// bytes are the working set less this process's allocation and the host's available memory,
    /// the smaller: the figure the open's room rule holds a load to.
    #[must_use]
    pub fn free_bytes(&self) -> u64 {
        self.cards.iter().map(|d| d.free_bytes).max().unwrap_or(0)
    }

    /// The `machine` object of the JSON contract.
    #[must_use]
    pub fn json(&self) -> Value {
        let cards: Vec<Value> = self
            .cards
            .iter()
            .map(|d| {
                json!({
                    "ordinal": d.ordinal,
                    "name": d.name,
                    "cc": null,
                    "integrated": d.integrated,
                    "total": d.total_bytes,
                    "free": d.free_bytes,
                })
            })
            .collect();
        json!({
            "build": {"backend": "metal", "version": serve::VERSION, "commit": serve::COMMIT},
            "class": CLASS,
            "cards": cards,
            "host": {"room": self.host_room},
            "cache": {"dir": self.cache_root.display().to_string(), "free": self.cache_free},
        })
    }
}

/// The plan of one row, when it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The cache rows the start serves; `None` for an estimate, which reads no header.
    pub ctx: Option<u64>,
    pub fit: Fit,
}

/// The verdict on a row the seat plans only from its whole files ([`Row::plans_from_header`])
/// while the cache holds not all of them: the bytes of its whole set, the cache's part included
/// (what a load takes), against the `free` bytes of the device, no header read. The files then come to a start whole, and the start's own
/// fit check of them is the plan, with its `ctx` and the flags it judges.
///
/// # Errors
/// [`PlanRefusal`] `no-fit`, naming the bytes, when they exceed `free`.
pub fn estimate(set_bytes: u64, free: u64) -> Result<Plan, PlanRefusal> {
    if set_bytes > free {
        return Err(PlanRefusal {
            code: Code::NoFit.name().to_owned(),
            need_bytes: Some(set_bytes),
            ctx_offer: None,
            cause: String::new(),
        });
    }
    Ok(Plan {
        ctx: None,
        fit: Fit::Estimate,
    })
}

/// The refusal of one row: the plan's code word, the bytes it asked where it says, the count
/// of cache rows that would have held where a count is the cure, and the cause in the words of
/// the file's own fit check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanRefusal {
    pub code: String,
    pub need_bytes: Option<u64>,
    pub ctx_offer: Option<usize>,
    /// Empty for a row whose header could not be read: its cause is on stderr.
    pub cause: String,
}

impl PlanRefusal {
    /// The code word of a row whose header could not be read.
    pub const HEADER: &'static str = "header";

    /// The refusal of a row whose header could not be read; the cause is the caller's to print.
    #[must_use]
    pub fn header() -> PlanRefusal {
        PlanRefusal {
            code: Self::HEADER.to_owned(),
            need_bytes: None,
            ctx_offer: None,
            cause: String::new(),
        }
    }

    /// The refusal of a row the file's fit check refused, in the class of that refusal.
    #[must_use]
    pub fn of(unfit: &Unfit) -> PlanRefusal {
        PlanRefusal {
            code: unfit.code().name().to_owned(),
            need_bytes: unfit.need(),
            ctx_offer: unfit.ctx_offer(),
            cause: unfit.to_string(),
        }
    }
}

/// What the refusals of a pick say beyond their code word: the cache rows they offer instead of
/// the count asked (what a `--ctx` cure reads from them) and each row's own cause.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Offers {
    /// The most rows any `no-fit` refusal says would fit.
    pub fits: Option<usize>,
    /// The fewest rows any `usage` refusal says the file was trained to: the count every row takes.
    pub limit: Option<usize>,
    /// The cause each refused row gave, by variant, as its fit check words it.
    pub causes: Vec<(&'static str, String)>,
}

impl Offers {
    /// The cause the refusal of `variant` gave, when it gave one.
    #[must_use]
    pub fn cause_of(&self, variant: &str) -> Option<&str> {
        self.causes
            .iter()
            .find(|(v, _)| *v == variant)
            .map(|(_, cause)| cause.as_str())
    }

    /// Takes what the refusal of `row` offers and says.
    pub fn note(&mut self, row: &'static Row, refusal: &PlanRefusal) {
        if !refusal.cause.is_empty() {
            self.causes.push((row.variant, refusal.cause.clone()));
        }
        let Some(rows) = refusal.ctx_offer else {
            return;
        };
        match refusal.code.as_str() {
            "no-fit" => self.fits = Some(self.fits.map_or(rows, |had| had.max(rows))),
            "usage" => self.limit = Some(self.limit.map_or(rows, |had| had.min(rows))),
            _ => {}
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
    pub rejected: Vec<Rejected>,
}

impl Outcome {
    /// The least `need_bytes` among the plan's refusals, the figure a no-fit refusal names.
    #[must_use]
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

/// What a pick asks of the machine, one row at a time.
pub trait Asked {
    /// What the listing and the cache hold of `row`.
    fn listed(&mut self, row: &'static Row) -> Avail;

    /// The plan of `row`, read from its header.
    fn probe(&mut self, row: &'static Row) -> Result<Plan, PlanRefusal>;
}

/// The row of `target`'s model that holds, and every other candidate with a reason. The candidates
/// are the named variant alone, or every row of the model; a start that names no variant leaves
/// out the unverified rows. The rows are asked in rank order. The first row that holds is picked,
/// and the rows below it are not asked.
pub fn pick(target: &Target, cache_free: u64, ask: &mut dyn Asked) -> Outcome {
    let named = target.variant.is_some();
    let mut picked: Option<Picked> = None;
    let mut rejected: Vec<Rejected> = Vec::new();
    for row in target.model.rows {
        if target.variant.is_some_and(|variant| row.variant != variant) {
            continue;
        }
        if !named && !row.status.is_verified() {
            rejected.push(Rejected {
                row,
                why: Reason::Unverified,
            });
            continue;
        }
        if picked.is_some() {
            rejected.push(Rejected {
                row,
                why: Reason::RankedBelow,
            });
            continue;
        }
        let download_bytes = match ask.listed(row) {
            Avail::NotInRepo => {
                rejected.push(Rejected {
                    row,
                    why: Reason::NotInRepo,
                });
                continue;
            }
            Avail::OfflineUncached => {
                rejected.push(Rejected {
                    row,
                    why: Reason::OfflineUncached,
                });
                continue;
            }
            Avail::Present { download_bytes } if download_bytes > cache_free => {
                rejected.push(Rejected {
                    row,
                    why: Reason::DiskShort,
                });
                continue;
            }
            Avail::Present { download_bytes } => download_bytes,
        };
        match ask.probe(row) {
            Ok(plan) => {
                picked = Some(Picked {
                    row,
                    plan,
                    download_bytes,
                });
            }
            Err(refusal) => rejected.push(Rejected {
                row,
                why: Reason::Plan {
                    code: refusal.code,
                    need_bytes: refusal.need_bytes,
                },
            }),
        }
    }
    Outcome { picked, rejected }
}

/// Why a pick found no row, for the class of refusal it ends in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// No row of the model is in its repo.
    NotInRepo,
    /// No listing could be read and the cache holds none of the rows.
    Offline,
    /// The rows are there and the cache's drive cannot take the least of them.
    DiskShort,
    /// The rows that are there do not fit this Mac's memory.
    NoFit,
    /// The plan refused every considered row for one reason that is a class of its own (the word
    /// of a [`Code`](serve::exit::Code) that is not a lack of room), so the start ends in that
    /// class.
    PlanRefused(String),
    /// Every row of the model is one a start by name never takes on its own (an unverified row),
    /// so none was asked about the machine: a start that names a variant takes it.
    NamedOnly,
}

/// The class of an outcome with no picked row: the one reason every considered rejection shares
/// when they share one, else [`Why::NoFit`]. A row the pick left out by policy was never a
/// candidate, so it does not decide the class; a model with no other row is [`Why::NamedOnly`].
#[must_use]
pub fn why_none(outcome: &Outcome) -> Why {
    let considered: Vec<&Reason> = outcome
        .rejected
        .iter()
        .map(|r| &r.why)
        .filter(|why| !matches!(why, Reason::ExplicitOnly | Reason::Unverified))
        .collect();
    if considered.is_empty() && !outcome.rejected.is_empty() {
        return Why::NamedOnly;
    }
    let all =
        |want: fn(&Reason) -> bool| !considered.is_empty() && considered.iter().all(|r| want(r));
    if all(|why| matches!(why, Reason::NotInRepo)) {
        Why::NotInRepo
    } else if all(|why| matches!(why, Reason::OfflineUncached)) {
        Why::Offline
    } else if all(|why| matches!(why, Reason::DiskShort)) {
        Why::DiskShort
    } else if let Some(code) = shared_class(&considered) {
        Why::PlanRefused(code)
    } else {
        Why::NoFit
    }
}

/// The plan refusal code every one of `whys` carries, when it is one of the classes a start can
/// end in besides a fit refusal.
fn shared_class(whys: &[&Reason]) -> Option<String> {
    let mut codes = whys.iter().map(|why| match why {
        Reason::Plan { code, .. } => Some(code.as_str()),
        _ => None,
    });
    let first = codes.next()??;
    (["unsupported", "usage", "lever"].contains(&first) && codes.all(|code| code == Some(first)))
        .then(|| first.to_owned())
}

/// The variant of `model` one step smaller than `row`: among its verified rows, the largest one
/// under `row`'s bytes. `None` when no row is smaller.
#[must_use]
pub fn next_smaller(model: &'static Model, row: &Row) -> Option<&'static Row> {
    let rows: &'static [Row] = model.rows;
    rows.iter()
        .filter(|r| r.status.is_verified() && r.bytes < row.bytes)
        .max_by_key(|r| r.bytes)
}

/// The chosen row as the keys of the JSON contract's `pick` object. `ctx` is null for an estimate.
#[must_use]
pub fn pick_fields(picked: &Picked) -> Map<String, Value> {
    let mut fields = Map::new();
    let values = [
        ("variant", json!(picked.row.variant)),
        ("source", json!(picked.row.hf())),
        ("revision", json!(REVISION)),
        ("download", json!(picked.download_bytes)),
        ("cached", json!(picked.download_bytes == 0)),
        ("place", json!(PLACE)),
        ("ctx", json!(picked.plan.ctx)),
        ("slots", json!(1)),
        ("paged", json!(0)),
        ("fit", json!(picked.plan.fit.name())),
    ];
    for (key, value) in values {
        fields.insert(key.to_owned(), value);
    }
    fields
}

/// One model's entry of the JSON contract: its name and seat, the pick (`null` when nothing
/// holds) and every other candidate with its one reason word.
#[must_use]
pub fn model_json(model: &Model, outcome: &Outcome) -> Value {
    json!({
        "name": model.name,
        "seat": SEAT,
        "pick": outcome.picked.as_ref().map(|p| Value::Object(pick_fields(p))),
        "rejected": outcome
            .rejected
            .iter()
            .map(|r| json!({"variant": r.row.variant, "why": r.why.to_string()}))
            .collect::<Vec<_>>(),
    })
}

/// The `seat` of every entry: the one server that starts a model on a Mac.
pub const SEAT: &str = "metal";

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use hf::catalog::{Format, Picked as CatalogPicked, Plan as CatalogPlan, Row as CatalogRow};

    use super::*;

    /// A model of three rows in rank order: a verified folder, a verified GGUF and an unverified
    /// GGUF.
    static MODEL: Model = Model {
        name: "tiny",
        aliases: &["t"],
        rows: &[
            Row {
                variant: "mlx-4bit",
                kind: Kind::Folder,
                repo: "o/Tiny-4bit",
                bytes: 12,
                status: Status::Verified { evidence: "gate" },
            },
            Row {
                variant: "Q4_K_M",
                kind: Kind::Gguf,
                repo: "o/Tiny-GGUF",
                bytes: 10,
                status: Status::Verified { evidence: "gate" },
            },
            Row {
                variant: "UD-Q4_K_XL",
                kind: Kind::Gguf,
                repo: "o/Tiny-UD",
                bytes: 14,
                status: Status::Unverified { why: "no gate" },
            },
        ],
    };

    fn target(variant: Option<&'static str>) -> Target {
        Target {
            model: &MODEL,
            variant,
        }
    }

    /// A machine as a script says: each row listed as `listing` answers (a row it does not name is
    /// uncached at its table bytes) and planned by a rule of its table bytes against `free` (a row
    /// larger than the room is `no-fit`, naming its bytes); the rows asked.
    struct Script {
        free: u64,
        listing: Vec<(&'static str, Avail)>,
        asked: Vec<&'static str>,
    }

    impl Script {
        fn new(free: u64) -> Script {
            Script {
                free,
                listing: Vec::new(),
                asked: Vec::new(),
            }
        }
    }

    impl Asked for Script {
        fn listed(&mut self, row: &'static Row) -> Avail {
            self.listing
                .iter()
                .find(|(variant, _)| *variant == row.variant)
                .map_or(
                    Avail::Present {
                        download_bytes: row.bytes,
                    },
                    |(_, listed)| *listed,
                )
        }

        fn probe(&mut self, row: &'static Row) -> Result<Plan, PlanRefusal> {
            self.asked.push(row.variant);
            if row.bytes > self.free {
                return Err(PlanRefusal {
                    code: "no-fit".to_owned(),
                    need_bytes: Some(row.bytes),
                    ctx_offer: None,
                    cause: String::new(),
                });
            }
            Ok(Plan {
                ctx: Some(4096),
                fit: Fit::Planned,
            })
        }
    }

    /// Picks `target` on a script with `free` bytes of room and `cache_free` of cache.
    fn run(target: &Target, free: u64, cache_free: u64) -> (Outcome, Vec<&'static str>) {
        let mut script = Script::new(free);
        let outcome = pick(target, cache_free, &mut script);
        (outcome, script.asked)
    }

    fn whys(outcome: &Outcome) -> Vec<(&'static str, String)> {
        outcome
            .rejected
            .iter()
            .map(|r| (r.row.variant, r.why.to_string()))
            .collect()
    }

    /// An estimate holds on its bytes alone and says so: `fit` `estimate` and a `ctx` of null,
    /// where a plan's is a number; a room under the bytes is `no-fit` naming them. Mutant: an
    /// estimate that carries a `ctx` or passes a room under its bytes.
    #[test]
    fn an_estimate_is_decided_on_bytes_and_has_no_ctx() {
        assert_eq!(
            estimate(100, 100).expect("holds"),
            estimate(1, 100).expect("holds")
        );
        let refused = estimate(101, 100).expect_err("short");
        assert_eq!(
            (refused.code.as_str(), refused.need_bytes),
            ("no-fit", Some(101))
        );
        let picked = Picked {
            row: &MODEL.rows[0],
            plan: estimate(1, 100).expect("holds"),
            download_bytes: 1,
        };
        let fields = pick_fields(&picked);
        assert_eq!(fields["fit"], "estimate");
        assert_eq!(fields["ctx"], Value::Null);
    }

    /// The best-ranked verified row that holds is picked; the row below it is never asked and the
    /// unverified row is left out by policy. Mutant: a pick that asks every row.
    #[test]
    fn the_first_row_that_holds_wins_and_the_rest_are_not_asked() {
        let (outcome, asked) = run(&target(None), 100, 1_000);
        let picked = outcome.picked.as_ref().expect("a pick");
        assert_eq!(picked.row.variant, "mlx-4bit");
        assert_eq!(picked.download_bytes, 12);
        assert_eq!(picked.plan.fit, Fit::Planned);
        assert_eq!(asked, ["mlx-4bit"]);
        assert_eq!(
            whys(&outcome),
            [
                ("Q4_K_M", "ranked-below".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
    }

    /// A row the plan refuses is rejected with the plan's word and the bytes it asked, and the
    /// next row is asked: the smaller file wins. Mutant: a pick that ends at the first refusal.
    #[test]
    fn a_row_larger_than_the_room_is_rejected_and_the_next_is_asked() {
        let (outcome, asked) = run(&target(None), 11, 1_000);
        assert_eq!(asked, ["mlx-4bit", "Q4_K_M"]);
        assert_eq!(
            outcome.picked.as_ref().expect("a pick").row.variant,
            "Q4_K_M"
        );
        assert_eq!(
            whys(&outcome),
            [
                ("mlx-4bit", "plan:no-fit".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
        let (none, _) = run(&target(None), 9, 1_000);
        assert!(none.picked.is_none());
        assert_eq!(none.least_need_bytes(), Some(10));
    }

    /// A named variant is the only candidate, and it is asked though it is unverified: a start
    /// that names a row takes it.
    #[test]
    fn a_named_variant_is_taken_though_unverified() {
        let (outcome, asked) = run(&target(Some("UD-Q4_K_XL")), 100, 1_000);
        assert_eq!(outcome.picked.expect("a pick").row.variant, "UD-Q4_K_XL");
        assert_eq!(asked, ["UD-Q4_K_XL"]);
        assert!(outcome.rejected.is_empty());
    }

    /// The listing's and the cache's words: a repo without the set, a hub that cannot be reached
    /// with nothing cached and a download larger than the cache's room each reject the row with
    /// their own word, and a rejected row is never planned.
    #[test]
    fn the_listing_and_the_cache_reject_a_row_by_name() {
        let mut script = Script::new(1_000);
        script.listing = vec![
            ("mlx-4bit", Avail::NotInRepo),
            (
                "Q4_K_M",
                Avail::Present {
                    download_bytes: 101,
                },
            ),
            ("UD-Q4_K_XL", Avail::OfflineUncached),
        ];
        let outcome = pick(&target(None), 100, &mut script);
        assert!(script.asked.is_empty());
        assert_eq!(
            whys(&outcome),
            [
                ("mlx-4bit", "not-in-repo".to_owned()),
                ("Q4_K_M", "disk-short".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
        let offline = pick(&target(Some("UD-Q4_K_XL")), 100, &mut script);
        assert_eq!(
            whys(&offline),
            [("UD-Q4_K_XL", "offline-uncached".to_owned())]
        );
        assert!(script.asked.is_empty());
    }

    /// A cached set has nothing to download, and the pick says so.
    #[test]
    fn a_cached_set_downloads_nothing() {
        struct Cached;
        impl Asked for Cached {
            fn listed(&mut self, _: &'static Row) -> Avail {
                Avail::Present { download_bytes: 0 }
            }

            fn probe(&mut self, _: &'static Row) -> Result<Plan, PlanRefusal> {
                Ok(Plan {
                    ctx: Some(4096),
                    fit: Fit::Planned,
                })
            }
        }
        let outcome = pick(&target(None), 0, &mut Cached);
        let fields = pick_fields(&outcome.picked.expect("a pick"));
        assert_eq!(fields["download"], 0);
        assert_eq!(fields["cached"], true);
        assert_eq!(fields["fit"], "planned");
        assert_eq!(fields["ctx"], 4096);
    }

    /// A target is `NAME` or `NAME:VARIANT`, a model by its name or alias and a variant by its
    /// row, in any case; an unknown one is refused listing what is known.
    #[test]
    fn a_target_names_a_model_and_a_variant() {
        let t = Target::parse("qwen3.6-35b-a3b:q4_k_m").expect("a target");
        assert_eq!(t.model.name, "qwen3.6-35b-a3b");
        assert_eq!(t.variant, Some("Q4_K_M"));
        assert_eq!(t.to_string(), "qwen3.6-35b-a3b:Q4_K_M");
        let alias = Target::parse("QWEN3").expect("an alias");
        assert_eq!(alias.model.name, "qwen3-30b-a3b-instruct-2507");
        let unknown = Target::parse("nope").unwrap_err().to_string();
        assert!(unknown.contains("qwen3.6-35b-a3b"), "{unknown}");
        let variant = Target::parse("qwen3.6-35b-a3b:Q9").unwrap_err().to_string();
        assert!(variant.contains("mlx-4bit"), "{variant}");
        assert!(Target::parse("qwen3.6-35b-a3b:").is_err());
    }

    /// The `pick` object carries the keys the CUDA server's pick carries, in its order, and each
    /// rejected entry the same two. Mutant: a key dropped or renamed here.
    #[test]
    fn the_pick_object_has_the_cuda_servers_keys() {
        let theirs = CatalogRow {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "o/r",
            revision: "main",
            format: Format::Gguf4,
            bytes: None,
            status: Status::Verified { evidence: "x" },
        };
        let theirs = hf::catalog::pick_fields(&CatalogPicked {
            row: Box::leak(Box::new(theirs)),
            plan: CatalogPlan {
                place: "a".to_owned(),
                ctx: 1,
                slots: 1,
                host_bytes: 0,
                paged_bytes: 0,
                fit: Fit::Planned,
                tiers: None,
            },
            download_bytes: 0,
        });
        let (outcome, _) = run(&target(None), 100, 1_000);
        let ours = pick_fields(&outcome.picked.expect("a pick"));
        assert_eq!(
            ours.keys().collect::<Vec<_>>(),
            theirs.keys().collect::<Vec<_>>()
        );
        let entry = model_json(&MODEL, &run(&target(None), 100, 1_000).0);
        assert_eq!(
            entry
                .as_object()
                .expect("an object")
                .keys()
                .collect::<Vec<_>>(),
            ["name", "seat", "pick", "rejected"]
        );
        let words: BTreeSet<&str> = entry["rejected"]
            .as_array()
            .expect("a list")
            .iter()
            .flat_map(|r| r.as_object().expect("an object").keys().map(String::as_str))
            .collect();
        assert_eq!(words, BTreeSet::from(["variant", "why"]));
    }

    fn rejecting(whys: &[Reason]) -> Outcome {
        Outcome {
            picked: None,
            rejected: whys
                .iter()
                .enumerate()
                .map(|(i, why)| Rejected {
                    row: &MODEL.rows[i],
                    why: why.clone(),
                })
                .collect(),
        }
    }

    fn plan(code: &str) -> Reason {
        Reason::Plan {
            code: code.to_owned(),
            need_bytes: None,
        }
    }

    /// The class a pick without a row ends in is the one reason its considered rejections share;
    /// rows left out by policy do not decide it, a model with only such rows is named-only, and
    /// mixed reasons are a lack of room. Mutant: a class that counts the unverified row.
    #[test]
    fn a_pick_with_no_row_ends_in_the_class_its_rejections_share() {
        use Reason::{DiskShort, NotInRepo, OfflineUncached, Unverified};
        let cases = [
            (vec![NotInRepo, NotInRepo, Unverified], Why::NotInRepo),
            (vec![OfflineUncached, OfflineUncached], Why::Offline),
            (vec![DiskShort, Unverified], Why::DiskShort),
            (vec![plan("no-fit"), Unverified], Why::NoFit),
            (vec![NotInRepo, plan("no-fit")], Why::NoFit),
            (
                vec![plan("unsupported"), plan("unsupported")],
                Why::PlanRefused("unsupported".to_owned()),
            ),
            (
                vec![plan("usage"), plan("usage")],
                Why::PlanRefused("usage".to_owned()),
            ),
            (
                vec![plan("lever"), plan("lever")],
                Why::PlanRefused("lever".to_owned()),
            ),
            (vec![plan("header"), plan("header")], Why::NoFit),
            (vec![plan("unsupported"), plan("no-fit")], Why::NoFit),
            (vec![Unverified, Unverified], Why::NamedOnly),
        ];
        for (whys, want) in cases {
            assert_eq!(why_none(&rejecting(&whys)), want, "{whys:?}");
        }
    }

    /// The rows a pick offers instead of the count asked: of the `no-fit` refusals the most that
    /// fit (some row holds there), of the `usage` ones the fewest a file was trained to (every row
    /// takes it); a refusal in another class offers none. Mutant: the two folds swapped.
    #[test]
    fn the_offers_are_the_most_that_fit_and_the_fewest_trained() {
        let refusal = |code: &str, rows: Option<usize>| PlanRefusal {
            code: code.to_owned(),
            need_bytes: None,
            ctx_offer: rows,
            cause: format!("{code} at {rows:?}"),
        };
        let walk = [
            ("no-fit", Some(100)),
            ("no-fit", Some(300)),
            ("no-fit", None),
            ("usage", Some(4096)),
            ("usage", Some(2048)),
            ("unsupported", Some(1)),
            ("header", Some(1)),
        ];
        let mut offers = Offers::default();
        for (code, rows) in walk {
            offers.note(&MODEL.rows[0], &refusal(code, rows));
        }
        assert_eq!(
            offers,
            Offers {
                fits: Some(300),
                limit: Some(2048),
                causes: walk
                    .iter()
                    .map(|(code, rows)| (MODEL.rows[0].variant, format!("{code} at {rows:?}")))
                    .collect(),
            }
        );
        assert_eq!(Offers::default().fits, None);
    }

    /// Each refused row's cause is kept under its own variant, and a row that gave none (a header
    /// that could not be read) has none. Mutant: a cause kept under the first row for all.
    #[test]
    fn a_refused_row_keeps_its_cause_under_its_variant() {
        let said = |cause: &str| PlanRefusal {
            code: "usage".to_owned(),
            need_bytes: None,
            ctx_offer: None,
            cause: cause.to_owned(),
        };
        let first = "a cache of 9 rows; the file was trained to 4";
        let second = "a cache of 9 rows; the file was trained to 6";
        let mut offers = Offers::default();
        offers.note(&MODEL.rows[0], &said(first));
        offers.note(&MODEL.rows[1], &said(second));
        offers.note(&MODEL.rows[2], &PlanRefusal::header());
        assert_eq!(offers.cause_of(MODEL.rows[0].variant), Some(first));
        assert_eq!(offers.cause_of(MODEL.rows[1].variant), Some(second));
        assert_eq!(offers.cause_of(MODEL.rows[2].variant), None);
    }

    /// The next variant down is the largest verified row under the one that did not fit; a row
    /// that is smallest, or an unverified smaller one, offers none.
    #[test]
    fn the_next_smaller_row_is_verified_and_under_the_bytes() {
        let big = &MODEL.rows[0];
        assert_eq!(next_smaller(&MODEL, big).map(|r| r.variant), Some("Q4_K_M"));
        assert_eq!(next_smaller(&MODEL, &MODEL.rows[1]), None);
        assert_eq!(
            next_smaller(&MODEL, &MODEL.rows[2]).map(|r| r.variant),
            Some("mlx-4bit")
        );
        // An unverified row under the one that did not fit is never offered.
        static UNVERIFIED_BELOW: Model = Model {
            name: "below",
            aliases: &[],
            rows: &[
                Row {
                    variant: "mlx-4bit",
                    kind: Kind::Folder,
                    repo: "o/Below-4bit",
                    bytes: 12,
                    status: Status::Verified { evidence: "gate" },
                },
                Row {
                    variant: "Q4_K_M",
                    kind: Kind::Gguf,
                    repo: "o/Below-GGUF",
                    bytes: 10,
                    status: Status::Unverified { why: "no gate" },
                },
            ],
        };
        assert_eq!(
            next_smaller(&UNVERIFIED_BELOW, &UNVERIFIED_BELOW.rows[0]),
            None
        );
    }
}
