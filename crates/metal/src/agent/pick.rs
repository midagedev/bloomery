//! The pick of a start by name on a Mac: the row of a model that holds in this Mac's unified memory.
//!
//! The vocabulary is the CUDA server's ([`hf::catalog`]): a rejected row's one word is a
//! [`Reason`], a plan's confidence a [`Fit`], what the hub and the cache hold of a row a
//! [`Listed`] (which also carries the set's bytes), and the JSON documents carry the same keys
//! (`machine`, `models`, `pick`, `machine_pick`, `rejected`), with the same words and figures
//! ([`hf::catalog::recommend`]). The rule differs by one fact: a Mac has one pool of memory, so a
//! row either holds or does not, and the first row of the rank order that holds wins. The rows of
//! a model are in rank order, fastest first.
//!
//! The pick is judged by the room now ([`Rooms::now`]: the device's free bytes) and the machine's
//! pick by the room the Mac has with nothing else holding it ([`Rooms::machine`]: the device's
//! working-set ceiling, the `total` the machine object prints). A row refused for lack of room now
//! is asked once more at the ceiling: it holds there (`plan:no-fit-now`, and it is the machine's
//! pick when no better row holds the ceiling) or it does not (`plan:no-fit`). A row that holds now
//! holds the ceiling, and is the machine's pick when no better row holds it, so the machine's pick
//! is never a smaller model than the pick.
//!
//! Every row the pick asks about is planned from its header (`fit: planned`, [`super::fit`]): the
//! cache's own file when it holds the set whole, else a header-only copy read from the hub by
//! range. A row whose header cannot be read is rejected as `plan:header`, with the cause on stderr.
//! A folder whose plan reads tensor data ([`super::rows::WHOLE_FILES`]) has no header-only plan:
//! with its set not whole in the cache it is decided from its bytes alone (`fit: estimate`,
//! [`estimate`]), and the start plans the folder once it is downloaded.

use std::path::PathBuf;

use bloomery_placement::placement::devices::DeviceInfo;
use hf::catalog::recommend::{self, Judged, NO_FIT, OnMachine};
use hf::catalog::{Avail, CatalogError, Files, Fit, Kind, Lacking, Reason, Status};
use serde_json::{Map, Value, json};
use serve::exit::Code;

use super::fit::{Unfit, Wants};
use super::refuse::Refusal;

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

    /// Whether a start of this model by name opens its own image tower beside the session: every
    /// row is a folder in [`super::rows::FOLDER_TOWER`], so the pick asks the tower's bytes of the
    /// room before it fetches the folder.
    #[must_use]
    pub fn opens_folder_tower(&self) -> bool {
        !self.rows.is_empty()
            && self.rows.iter().all(|row| {
                row.kind == Kind::Folder && super::rows::FOLDER_TOWER.contains(&row.repo)
            })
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

/// The refusal of a start on a machine whose census lists no device.
pub const NO_DEVICE: &str = "this machine has no Metal device";

impl Machine {
    /// The bytes a load may take: the largest free figure among the devices. A device's free
    /// bytes are the working set less this process's allocation and the host's available memory,
    /// the smaller: the figure the open's room rule holds a load to.
    fn free_bytes(&self) -> Option<u64> {
        self.cards.iter().map(|d| d.free_bytes).max()
    }

    /// The bytes a load may take with nothing else holding the room: the largest working-set
    /// ceiling among the devices, the `total` the machine object prints.
    fn total_bytes(&self) -> Option<u64> {
        self.cards.iter().map(|d| d.total_bytes).max()
    }

    /// The two rooms a plan is judged by under `wants`: the room now and the machine's own, each
    /// less the bytes the image tower asks beside the session ([`Wants::room_in`]). The one
    /// reading every figure of a pick, a refusal and the start's fit check takes its room from.
    ///
    /// # Errors
    /// `no-device` for a machine with no Metal device: no room is no room of 0 bytes.
    pub fn rooms(&self, wants: &Wants) -> Result<Rooms, Refusal> {
        match (self.free_bytes(), self.total_bytes()) {
            (Some(free), Some(total)) => Ok(Rooms {
                now: wants.room_in(free),
                machine: wants.room_in(total),
            }),
            _ => Err(Refusal::new(Code::NoDevice, NO_DEVICE)),
        }
    }

    /// The `disk` object of the JSON contract: the models volume and its free bytes.
    #[must_use]
    pub fn disk(&self) -> Value {
        recommend::disk(&self.cache_root, self.cache_free)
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

/// The room a plan is asked in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Room {
    /// The device's free bytes now.
    Now,
    /// The device's working-set ceiling: the room with nothing else holding it.
    Machine,
}

/// The two rooms in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rooms {
    /// The device's free bytes now.
    pub now: u64,
    /// The device's working-set ceiling.
    pub machine: u64,
}

impl Rooms {
    /// The bytes of `room`.
    #[must_use]
    pub fn bytes(&self, room: Room) -> u64 {
        match room {
            Room::Now => self.now,
            Room::Machine => self.machine,
        }
    }
}

/// The plan of one row, when it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The cache rows the start serves; `None` for an estimate, which reads no header.
    pub ctx: Option<u64>,
    pub fit: Fit,
    /// The bytes the plan takes of the room: what the session asks of the driver at `ctx`, or an
    /// estimate's set bytes.
    pub need: u64,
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
        need: set_bytes,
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

/// What the refusals of a pick say beyond their code word: the cache rows a `usage` refusal says
/// the file was trained to and each row's own cause. The rows a lack of room offers are the
/// rejection's own ([`Outcome::nearest_refusal`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Offers {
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
        if refusal.code == "usage" {
            self.limit = Some(self.limit.map_or(rows, |had| had.min(rows)));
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
    /// The plan's need against the room now, which holds it: `short` is 0.
    pub judged: Judged,
    /// The bytes the cache's volume lacks for what is left to write ([`recommend::disk_short`]):
    /// where no row that holds fits the volume the pick is the best by memory, and a start
    /// refuses it for this.
    pub disk_short: Option<u64>,
}

/// The row that holds the machine with nothing else holding the room: its plan there and what it
/// takes against the room now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachinePicked {
    pub row: &'static Row,
    /// The plan at the machine's room, or the plan now where the row holds now.
    pub plan: Plan,
    /// Bytes still to fetch; 0 when the cache holds a verified set.
    pub download_bytes: u64,
    /// The plan's need against the room now: `short` is 0 when the row holds now, and for a row
    /// that does not, the refusal's own shortage and the room it had.
    pub judged: Judged,
    /// The bytes the cache's volume lacks for `download_bytes`.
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
    /// The best verified row that holds the machine; `None` when none does.
    pub machine_picked: Option<MachinePicked>,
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

    /// The refusal of the row the room came nearest to holding: what its plan took, what it had
    /// and the largest context that holds, all three of the one refusal
    /// ([`hf::catalog::nearest_refusal`]), as the start's refusal states them.
    #[must_use]
    pub fn nearest_refusal(&self) -> Option<Lacking> {
        hf::catalog::nearest_refusal(self.rejected.iter().map(|rejected| &rejected.why))
    }
}

/// What a pick asks of the machine, one row at a time.
pub trait Asked {
    /// What the listing and the cache hold of `row`.
    fn listed(&mut self, row: &'static Row) -> Avail;

    /// The plan of `row`, read from its header, in `room`.
    fn probe(&mut self, row: &'static Row, room: Room) -> Result<Plan, PlanRefusal>;
}

/// A row that holds the machine, in the order the pick asks: what a pick or a machine pick says
/// of it.
struct Holder {
    row: &'static Row,
    plan: Plan,
    download_bytes: u64,
    judged: Judged,
    disk_short: Option<u64>,
    /// The row holds the room now, and so can be the pick.
    now: bool,
}

/// The row of `target`'s model that holds now, the best row that holds the machine, and every
/// other candidate with a reason. The candidates are the named variant alone, or every row of the
/// model; a start that names no variant leaves out the unverified rows. The rows are asked in rank
/// order, in the room now. A row refused for lack of room is asked again at the machine's: the
/// first row that holds there is the machine's pick when none above it did, and the row's word
/// says which refusal it was ([`recommend::plan_word`]); a row that holds now holds the machine
/// too. The machine's pick is never a smaller model than the pick.
///
/// Memory and disk are two verdicts, and a start takes what can start
/// ([`recommend::prefer_disk`]): among the rows that hold now, the first one the cache's volume
/// can take is picked, and the better ones it cannot take are [`Reason::DiskShort`] with the bytes
/// the volume lacks; the rows below the pick are not asked. Where no row that holds fits the
/// volume the pick is the first by memory with its `disk_short`, no row is left out for the disk,
/// and a start refuses the pick. The machine's pick follows the same rule among the rows ranked at
/// or above the pick.
pub fn pick(target: &Target, cache_free: u64, rooms: Rooms, ask: &mut dyn Asked) -> Outcome {
    let named = target.variant.is_some();
    let mut holders: Vec<Holder> = Vec::new();
    let mut rejected: Vec<Rejected> = Vec::new();
    // A row that holds now and fits the volume is in hand: no row below it is asked.
    let mut taken = false;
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
        if taken {
            rejected.push(Rejected {
                row,
                why: Reason::RankedBelow,
            });
            continue;
        }
        let (download_bytes, held) = match ask.listed(row) {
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
            Avail::Present {
                download_bytes,
                held,
            } => (download_bytes, held),
        };
        let disk_short = recommend::disk_short(download_bytes, held, cache_free);
        match ask.probe(row, Room::Now) {
            Ok(plan) => {
                taken = disk_short.is_none();
                holders.push(Holder {
                    row,
                    judged: Judged::against(plan.need, rooms.now),
                    plan,
                    download_bytes,
                    disk_short,
                    now: true,
                });
            }
            Err(refusal) => {
                let on_machine = (refusal.code == NO_FIT).then(|| ask.probe(row, Room::Machine));
                let word = match &on_machine {
                    None => OnMachine::Refused(&refusal.code),
                    Some(Ok(_)) => OnMachine::Holds,
                    Some(Err(machine)) => OnMachine::Refused(&machine.code),
                };
                let code = recommend::plan_word(&refusal.code, word);
                // The room is read where the refusal stated what it compared with it.
                let room = refusal.need_bytes.map(|_| rooms.now);
                if let Some(Ok(plan)) = on_machine {
                    holders.push(Holder {
                        row,
                        download_bytes,
                        judged: Judged::refused(Some(plan.need), refusal.need_bytes, room),
                        disk_short,
                        plan,
                        now: false,
                    });
                }
                rejected.push(Rejected {
                    row,
                    why: Reason::Plan {
                        code,
                        need_bytes: refusal.need_bytes,
                        room_bytes: room,
                        ctx_fits: refusal.ctx_offer.and_then(|rows| u64::try_from(rows).ok()),
                    },
                });
            }
        }
    }

    // The pick: the first row that holds now and fits the volume, else the first that holds now.
    let starts: Vec<usize> = (0..holders.len()).filter(|&at| holders[at].now).collect();
    let disks: Vec<Option<u64>> = starts.iter().map(|&at| holders[at].disk_short).collect();
    let chosen = recommend::prefer_disk(&disks).map(|at| (at, starts[at]));
    // The machine's pick: the same rule over the rows at or above the pick (all, with no pick).
    let pool = chosen.map_or(holders.len(), |(_, at)| at + 1);
    let disks: Vec<Option<u64>> = holders[..pool].iter().map(|h| h.disk_short).collect();
    let machine = recommend::prefer_disk(&disks);
    // The rows that hold now and are not the pick: the better ones lacked the volume, the ones
    // below rank below.
    for (at, holder) in holders.iter().enumerate().filter(|(_, h)| h.now) {
        let Some((_, picked)) = chosen else { break };
        if at == picked {
            continue;
        }
        rejected.push(Rejected {
            row: holder.row,
            why: match holder.disk_short {
                Some(short) if at < picked => Reason::DiskShort(short),
                _ => Reason::RankedBelow,
            },
        });
    }
    rejected.sort_by_key(|r| {
        target
            .model
            .rows
            .iter()
            .position(|row| row.variant == r.row.variant)
    });
    let machine_picked = machine.map(|at| {
        let holder = &holders[at];
        MachinePicked {
            row: holder.row,
            plan: holder.plan.clone(),
            download_bytes: holder.download_bytes,
            judged: holder.judged,
            disk_short: holder.disk_short,
        }
    });
    let picked = chosen.map(|(_, at)| {
        let holder = &holders[at];
        Picked {
            row: holder.row,
            plan: holder.plan.clone(),
            download_bytes: holder.download_bytes,
            judged: holder.judged,
            disk_short: holder.disk_short,
        }
    });
    Outcome {
        picked,
        machine_picked,
        rejected,
    }
}

/// Why a pick found no row, for the class of refusal it ends in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// No row of the model is in its repo.
    NotInRepo,
    /// No listing could be read and the cache holds none of the rows.
    Offline,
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

/// The keys a pick and a machine pick share. `ctx` is null for an estimate.
fn plan_fields(row: &Row, plan: &Plan, download_bytes: u64) -> Map<String, Value> {
    let mut fields = Map::new();
    let values = [
        ("variant", json!(row.variant)),
        ("source", json!(row.hf())),
        ("revision", json!(REVISION)),
        ("download", json!(download_bytes)),
        ("cached", json!(download_bytes == 0)),
        ("place", json!(PLACE)),
        ("ctx", json!(plan.ctx)),
        ("slots", json!(1)),
        ("paged", json!(0)),
        ("fit", json!(plan.fit.name())),
    ];
    for (key, value) in values {
        fields.insert(key.to_owned(), value);
    }
    fields
}

/// The chosen row as the keys of the JSON contract's `pick` object, its verdicts last: `need`,
/// `room` (the room now), `short` and `disk_short`. `ctx` is null for an estimate.
#[must_use]
pub fn pick_fields(picked: &Picked) -> Map<String, Value> {
    recommend::with_verdicts(
        plan_fields(picked.row, &picked.plan, picked.download_bytes),
        picked.judged,
        picked.disk_short,
    )
}

/// The machine's pick as the keys of the JSON contract's `machine_pick` object: the pick's keys
/// with its verdicts last.
#[must_use]
pub fn machine_fields(machine: &MachinePicked) -> Map<String, Value> {
    recommend::with_verdicts(
        plan_fields(machine.row, &machine.plan, machine.download_bytes),
        machine.judged,
        machine.disk_short,
    )
}

/// One model's entry of the JSON contract: its name and seat, the pick (`null` when nothing
/// holds now), the machine's pick (`null` when nothing holds the machine) and every other
/// candidate with its one reason word.
#[must_use]
pub fn model_json(model: &Model, outcome: &Outcome) -> Value {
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
        SEAT,
        outcome.picked.as_ref().map(pick_fields),
        outcome.machine_picked.as_ref().map(machine_fields),
        &rejected,
    )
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
    /// uncached at its table bytes) and planned by a rule of its table bytes against `free` now
    /// and `machine` with nothing else holding the room (a row larger than the room is `no-fit`,
    /// naming its bytes); the rows asked in each room.
    struct Script {
        free: u64,
        machine: u64,
        listing: Vec<(&'static str, Avail)>,
        asked: Vec<&'static str>,
        asked_machine: Vec<&'static str>,
    }

    impl Script {
        /// A machine whose room is all free now.
        fn new(free: u64) -> Script {
            Script::on(free, free)
        }

        fn on(free: u64, machine: u64) -> Script {
            Script {
                free,
                machine,
                listing: Vec::new(),
                asked: Vec::new(),
                asked_machine: Vec::new(),
            }
        }

        fn rooms(&self) -> Rooms {
            Rooms {
                now: self.free,
                machine: self.machine,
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
                        held: 0,
                    },
                    |(_, listed)| *listed,
                )
        }

        fn probe(&mut self, row: &'static Row, room: Room) -> Result<Plan, PlanRefusal> {
            let free = match room {
                Room::Now => {
                    self.asked.push(row.variant);
                    self.free
                }
                Room::Machine => {
                    self.asked_machine.push(row.variant);
                    self.machine
                }
            };
            if row.bytes > free {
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
                need: row.bytes,
            })
        }
    }

    /// Picks `target` on a script with `free` bytes of room and `cache_free` of cache.
    fn run(target: &Target, free: u64, cache_free: u64) -> (Outcome, Vec<&'static str>) {
        let mut script = Script::new(free);
        let rooms = script.rooms();
        let outcome = pick(target, cache_free, rooms, &mut script);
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
        let (whole, small) = (
            estimate(100, 100).expect("holds"),
            estimate(1, 100).expect("holds"),
        );
        assert_eq!((whole.ctx, whole.fit), (small.ctx, small.fit));
        assert_eq!(
            (whole.need, small.need),
            (100, 1),
            "an estimate's need is its bytes"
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
            judged: Judged::against(1, 100),
            disk_short: None,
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

    /// The listing's words: a repo without the set and a hub that cannot be reached with nothing
    /// cached each reject the row with their own word, and a rejected row is never planned.
    #[test]
    fn the_listing_rejects_a_row_by_name() {
        let mut script = Script::new(1_000);
        script.listing = vec![
            ("mlx-4bit", Avail::NotInRepo),
            ("Q4_K_M", Avail::OfflineUncached),
            ("UD-Q4_K_XL", Avail::OfflineUncached),
        ];
        let rooms = script.rooms();
        let outcome = pick(&target(None), 100, rooms, &mut script);
        assert!(script.asked.is_empty());
        assert_eq!(
            whys(&outcome),
            [
                ("mlx-4bit", "not-in-repo".to_owned()),
                ("Q4_K_M", "offline-uncached".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
        let offline = pick(&target(Some("UD-Q4_K_XL")), 100, rooms, &mut script);
        assert_eq!(
            whys(&offline),
            [("UD-Q4_K_XL", "offline-uncached".to_owned())]
        );
        assert!(script.asked.is_empty());
    }

    /// The listing of the two verified rows of the test model: what each has still to fetch and
    /// what of it the volume holds already.
    fn listing(mlx: (u64, u64), gguf: (u64, u64)) -> Vec<(&'static str, Avail)> {
        let row = |(download_bytes, held)| Avail::Present {
            download_bytes,
            held,
        };
        vec![("mlx-4bit", row(mlx)), ("Q4_K_M", row(gguf))]
    }

    /// Memory and disk are two verdicts. Where no row that holds fits the volume, the first by
    /// memory is picked with the bytes the volume lacks, the machine's pick says the same, no row
    /// is left out for the disk, and the rows below it are asked (a row that fits both would be
    /// the pick) and rank below. A file already cached lacks none, a volume with exactly the bytes
    /// lacks none, and what the volume holds of a download is not written again. Mutant: the row
    /// refused before its plan once its download is past the cache's room, or a held part counted
    /// as still to write.
    #[test]
    fn where_no_row_fits_the_volume_the_first_by_memory_is_picked_with_the_bytes_it_lacks() {
        let mut script = Script::new(1_000);
        script.listing = listing((101, 0), (120, 0));
        let rooms = script.rooms();
        let outcome = pick(&target(None), 100, rooms, &mut script);
        assert_eq!(script.asked, ["mlx-4bit", "Q4_K_M"], "a row below may fit");
        let held = outcome.picked.as_ref().expect("picked by memory");
        assert_eq!((held.row.variant, held.disk_short), ("mlx-4bit", Some(1)));
        let wide = outcome.machine_picked.as_ref().expect("the machine's pick");
        assert_eq!((wide.row.variant, wide.disk_short), ("mlx-4bit", Some(1)));
        assert_eq!(
            whys(&outcome),
            [
                ("Q4_K_M", "ranked-below".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ],
            "no row is left out for the disk"
        );
        let entry = model_json(&MODEL, &outcome);
        assert_eq!(entry["pick"]["disk_short"], 1);
        assert_eq!(entry["machine_pick"]["disk_short"], 1);
        assert_eq!(entry["pick"]["short"], 0);
        // Exactly the room, a cached file in a volume with none, and a part on the volume that
        // leaves 2 bytes to write in a volume with 5: nothing lacks.
        for (download_bytes, held, cache_free) in [(101, 0, 101), (0, 0, 0), (101, 99, 5)] {
            let mut script = Script::new(1_000);
            script.listing = listing((download_bytes, held), (120, 0));
            let rooms = script.rooms();
            let outcome = pick(&target(None), cache_free, rooms, &mut script);
            assert_eq!(script.asked, ["mlx-4bit"], "the row fits the volume");
            let entry = model_json(&MODEL, &outcome);
            assert!(entry["pick"]["disk_short"].is_null(), "{entry}");
            assert!(entry["machine_pick"]["disk_short"].is_null(), "{entry}");
        }
        // The same download with nothing held lacks what the part would have covered.
        let mut script = Script::new(1_000);
        script.listing = listing((101, 0), (120, 0));
        let rooms = script.rooms();
        let outcome = pick(&target(None), 5, rooms, &mut script);
        assert_eq!(
            outcome.picked.as_ref().expect("picked").disk_short,
            Some(96)
        );
        // A model too large for the machine, with a volume too small: rejected for its memory,
        // and no disk is claimed.
        let mut script = Script::on(5, 9);
        script.listing = listing((50, 0), (50, 0));
        let rooms = script.rooms();
        let outcome = pick(&target(None), 1, rooms, &mut script);
        assert!(outcome.picked.is_none() && outcome.machine_picked.is_none());
        let entry = model_json(&MODEL, &outcome);
        assert!(!entry.to_string().contains("disk"), "{entry}");
    }

    /// A better-ranked row that holds and lacks the volume gives way to a row that fits both: the
    /// start takes what can start. The pick and the machine's pick are that row, and the skipped
    /// row is rejected as `disk-short` with the bytes it lacks. A row better than the pick that
    /// holds only the machine is the machine's pick, and the rows below the pick are not asked.
    /// Mutant: the pick the better row with its `disk_short`, or the word said without the bytes.
    #[test]
    fn a_row_that_lacks_the_volume_gives_way_to_one_that_fits_both() {
        let mut script = Script::new(1_000);
        script.listing = listing((101, 0), (10, 0));
        let rooms = script.rooms();
        let outcome = pick(&target(None), 100, rooms, &mut script);
        let held = outcome.picked.as_ref().expect("a pick");
        assert_eq!((held.row.variant, held.disk_short), ("Q4_K_M", None));
        let wide = outcome.machine_picked.as_ref().expect("the machine's pick");
        assert_eq!((wide.row.variant, wide.disk_short), ("Q4_K_M", None));
        assert_eq!(
            whys(&outcome),
            [
                ("mlx-4bit", "disk-short".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
        let entry = model_json(&MODEL, &outcome);
        assert_eq!(
            entry["rejected"][0],
            json!({"variant": "mlx-4bit", "why": "disk-short", "disk_short": 1})
        );
        recommend::check_entry(&entry, &["mlx-4bit", "Q4_K_M", "UD-Q4_K_XL"])
            .expect("the entry keeps its figures");
        // The room now holds the second row only: the first holds the machine and lacks the
        // volume, so the machine's pick is the second, and it is the pick.
        let mut script = Script::on(11, 1_000);
        script.listing = listing((101, 0), (10, 0));
        let rooms = script.rooms();
        let outcome = pick(&target(None), 100, rooms, &mut script);
        assert_eq!(
            outcome.picked.as_ref().map(|p| p.row.variant),
            Some("Q4_K_M")
        );
        assert_eq!(
            outcome.machine_picked.as_ref().map(|m| m.row.variant),
            Some("Q4_K_M")
        );
        assert_eq!(
            whys(&outcome),
            [
                ("mlx-4bit", "plan:no-fit-now".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
        // Nothing holds now; the first row holds the machine and lacks the volume, the second
        // holds the machine and fits it: the machine's pick is the second, with no pick.
        let mut script = Script::on(5, 1_000);
        script.listing = listing((101, 0), (10, 0));
        let rooms = script.rooms();
        let outcome = pick(&target(None), 100, rooms, &mut script);
        assert!(outcome.picked.is_none());
        let wide = outcome.machine_picked.as_ref().expect("the machine's pick");
        assert_eq!((wide.row.variant, wide.disk_short), ("Q4_K_M", None));
    }

    /// A machine with no Metal device has no room, and says so by name rather than a room of 0
    /// bytes. Mutant: the missing room read as 0.
    #[test]
    fn a_machine_with_no_device_has_no_rooms() {
        let machine = Machine {
            cards: Vec::new(),
            host_room: 1,
            cache_root: PathBuf::from("/cache"),
            cache_free: 1,
        };
        let refused = machine.rooms(&Wants::default()).expect_err("no rooms");
        assert_eq!(
            (refused.code, refused.message.as_str()),
            (Code::NoDevice, NO_DEVICE)
        );
    }

    /// A cached set has nothing to download, and the pick says so.
    #[test]
    fn a_cached_set_downloads_nothing() {
        struct Cached;
        impl Asked for Cached {
            fn listed(&mut self, _: &'static Row) -> Avail {
                Avail::Present {
                    download_bytes: 0,
                    held: 0,
                }
            }

            fn probe(&mut self, _: &'static Row, _: Room) -> Result<Plan, PlanRefusal> {
                Ok(Plan {
                    ctx: Some(4096),
                    fit: Fit::Planned,
                    need: 1,
                })
            }
        }
        let rooms = Rooms { now: 1, machine: 1 };
        let outcome = pick(&target(None), 0, rooms, &mut Cached);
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
                need_bytes: Some(1),
            },
            download_bytes: 0,
            disk_short: None,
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
            ["name", "seat", "pick", "machine_pick", "rejected"]
        );
        let words: BTreeSet<&str> = entry["rejected"]
            .as_array()
            .expect("a list")
            .iter()
            .flat_map(|r| r.as_object().expect("an object").keys().map(String::as_str))
            .collect();
        assert_eq!(words, BTreeSet::from(["variant", "why"]));
    }

    /// The user's Mac, 2026-12-08 (M4 Pro, 48 GB, a VM and other apps open): the device's working
    /// set 40,200,896,512 and 14,384,840,704 free. Every verified model of the table is asked in
    /// both rooms, a plan taking the row's file bytes alone (a floor: the live plan adds the
    /// context and the scratch). The ladder holds now: LFM3-1.7B, Qwen3.5-4B, Kestrel-4B-Coder,
    /// Qwen2.5-Coder-7B and Qwen3.5-9B, whose first row is the 8-bit folder (10.45 GB, which
    /// the room holds). Every other verified model fits the Mac and is short by its bytes less the
    /// room now, and the three models whose every row is unverified have neither pick. Mutant: the
    /// machine's room read as the room now (the machine's pick is then null for five models, as the
    /// user's welcome screen showed), or the 9B's 4-bit row ranked before its 8-bit one (its pick is
    /// then the 4-bit row).
    #[test]
    fn the_users_mac_splits_what_fits_the_machine_from_what_fits_now() {
        const TOTAL: u64 = 40_200_896_512;
        const FREE: u64 = 14_384_840_704;
        let mut table = Vec::new();
        for model in models() {
            let target = Target {
                model,
                variant: None,
            };
            let mut script = Script::on(FREE, TOTAL);
            let rooms = script.rooms();
            let outcome = pick(&target, u64::MAX, rooms, &mut script);
            let entry = model_json(model, &outcome);
            let order: Vec<&str> = model.rows.iter().map(|r| r.variant).collect();
            recommend::check_entry(&entry, &order).expect("the entry keeps its figures");
            let word = |v: &Value| v["variant"].as_str().unwrap_or("-").to_owned();
            table.push(format!(
                "{:<30} pick {:<9} machine_pick {:<9} short {:>13}  {}",
                model.name,
                word(&entry["pick"]),
                word(&entry["machine_pick"]),
                entry["machine_pick"]["short"].to_string(),
                outcome
                    .rejected
                    .iter()
                    .map(|r| format!("{}:{}", r.row.variant, r.why))
                    .collect::<Vec<_>>()
                    .join(" "),
            ));
        }
        println!("{}", table.join("\n"));
        let line = |name: &str| -> &String {
            table
                .iter()
                .find(|l| l.starts_with(&format!("{name:<30} ")))
                .unwrap_or_else(|| panic!("{name}: no line in {table:?}"))
        };
        let short = |name: &str, bytes: u64| {
            format!(
                "{name:<30} pick -         machine_pick mlx-4bit  short {:>13}",
                bytes - FREE
            )
        };
        let holds = |name: &str, variant: &str| {
            format!("{name:<30} pick {variant:<9} machine_pick {variant:<9} short             0")
        };
        for (name, bytes) in [
            ("qwen3.6-35b-a3b", 20_429_169_263),
            ("qwen3-30b-a3b-instruct-2507", 17_197_087_380),
            ("qwen3-coder-30b-a3b-instruct", 17_197_118_924),
            ("qwen3.8-27b", 16_074_310_928),
            ("inkling-2-mini", 17_334_682_159),
        ] {
            let want = short(name, bytes);
            assert!(
                line(name).starts_with(&want),
                "{}\n  want {want}",
                line(name)
            );
        }
        for (name, variant) in [
            ("lfm3-1.7b", "mlx-4bit"),
            ("qwen3.5-4b", "mlx-4bit"),
            ("kestrel-4b-coder", "mlx-4bit"),
            ("qwen2.5-coder-7b-instruct", "mlx-4bit"),
            ("qwen3.5-9b", "mlx-8bit"),
        ] {
            let want = holds(name, variant);
            assert!(
                line(name).starts_with(&want),
                "{}\n  want {want}",
                line(name)
            );
        }
        assert!(
            line("qwen3.6-35b-a3b")
                .ends_with("mlx-4bit:plan:no-fit-now Q4_K_M:unverified UD-Q4_K_XL:unverified")
        );
        for name in ["ornith-1.5-35b-a3b", "minicpm-v-4.7-35b-a3b", "sage-a1.5"] {
            assert!(
                line(name).contains("pick -         machine_pick -")
                    && !line(name).contains("plan:"),
                "{}",
                line(name)
            );
        }
        assert_eq!(table.len(), 13);
        // The machine's pick is also the pick, with nothing short, where the room now holds it.
        let mut script = Script::on(TOTAL, TOTAL);
        let rooms = script.rooms();
        for model in models() {
            let target = Target {
                model,
                variant: None,
            };
            let outcome = pick(&target, u64::MAX, rooms, &mut script);
            assert_eq!(
                outcome.picked.as_ref().map(|p| p.row.variant),
                outcome.machine_picked.as_ref().map(|m| m.row.variant),
                "{}",
                model.name
            );
            assert!(
                outcome
                    .machine_picked
                    .iter()
                    .all(|m| m.judged.short == Some(0))
            );
        }
    }

    /// The user's Mac with a volume of 20,000,000,000 free bytes (the 2026-12-08 table's volume
    /// was short of `qwen3.6-35b-a3b`, which the first reading said as `disk-short` and no pick at
    /// all): the largest model fits the machine, not now, and the volume lacks the bytes its file
    /// is past what is free. Only that model lacks disk; the rest fit the volume. Mutant: the
    /// download read as the lack.
    #[test]
    fn the_users_mac_with_a_small_volume_keeps_the_memory_verdict_of_the_largest_model() {
        const TOTAL: u64 = 40_200_896_512;
        const FREE: u64 = 14_384_840_704;
        const VOLUME: u64 = 20_000_000_000;
        for model in models() {
            let target = Target {
                model,
                variant: None,
            };
            let mut script = Script::on(FREE, TOTAL);
            let rooms = script.rooms();
            let outcome = pick(&target, VOLUME, rooms, &mut script);
            let entry = model_json(model, &outcome);
            let order: Vec<&str> = model.rows.iter().map(|r| r.variant).collect();
            recommend::check_entry(&entry, &order).expect("the entry keeps its figures");
            assert!(!entry["rejected"].to_string().contains("disk"), "{entry}");
            let lacking = (model.name == "qwen3.6-35b-a3b").then_some(429_169_263);
            assert_eq!(
                entry["machine_pick"]["disk_short"].as_u64(),
                lacking,
                "{}",
                model.name
            );
            if lacking.is_some() {
                assert!(entry["pick"].is_null(), "{entry}");
                assert_eq!(entry["machine_pick"]["variant"], "mlx-4bit");
            }
        }
    }

    /// A model too large for the machine even empty is `plan:no-fit` and has no machine pick, and
    /// one that fits the machine and not now is `plan:no-fit-now`: the two words never swap.
    /// Mutant: every plan refusal said `-now`.
    #[test]
    fn a_model_too_large_for_the_empty_machine_is_no_fit_with_no_machine_pick() {
        let mut script = Script::on(5, 9);
        let rooms = script.rooms();
        let outcome = pick(&target(None), 1_000, rooms, &mut script);
        assert!(outcome.picked.is_none() && outcome.machine_picked.is_none());
        assert_eq!(
            whys(&outcome),
            [
                ("mlx-4bit", "plan:no-fit".to_owned()),
                ("Q4_K_M", "plan:no-fit".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
        assert_eq!(script.asked_machine, ["mlx-4bit", "Q4_K_M"]);
        // Room for the second row on the machine alone: the first is too large for either, the
        // second fits the machine, is short by its bytes less the room now and is the machine's
        // pick.
        let mut script = Script::on(5, 11);
        let rooms = script.rooms();
        let outcome = pick(&target(None), 1_000, rooms, &mut script);
        assert!(outcome.picked.is_none());
        let machine = outcome.machine_picked.as_ref().expect("fits the machine");
        assert_eq!(machine.row.variant, "Q4_K_M");
        assert_eq!(
            (
                machine.judged.need,
                machine.judged.room,
                machine.judged.short
            ),
            (Some(10), Some(5), Some(5))
        );
        assert_eq!(
            whys(&outcome),
            [
                ("mlx-4bit", "plan:no-fit".to_owned()),
                ("Q4_K_M", "plan:no-fit-now".to_owned()),
                ("UD-Q4_K_XL", "unverified".to_owned()),
            ]
        );
    }

    /// A row refused for a reason that is not a lack of room is asked of no other room and keeps
    /// its word, and the rows below the pick are asked of neither room.
    #[test]
    fn only_a_lack_of_room_is_asked_again_at_the_machines() {
        struct Refusing(&'static str, Vec<Room>);
        impl Asked for Refusing {
            fn listed(&mut self, _: &'static Row) -> Avail {
                Avail::Present {
                    download_bytes: 0,
                    held: 0,
                }
            }

            fn probe(&mut self, _: &'static Row, room: Room) -> Result<Plan, PlanRefusal> {
                self.1.push(room);
                Err(PlanRefusal {
                    code: self.0.to_owned(),
                    need_bytes: None,
                    ctx_offer: None,
                    cause: String::new(),
                })
            }
        }
        let rooms = Rooms {
            now: 1,
            machine: 100,
        };
        for (code, asked) in [
            ("usage", vec![Room::Now]),
            ("header", vec![Room::Now]),
            ("no-fit", vec![Room::Now, Room::Machine]),
        ] {
            let mut ask = Refusing(code, Vec::new());
            let outcome = pick(
                &Target {
                    model: &MODEL,
                    variant: Some("Q4_K_M"),
                },
                1_000,
                rooms,
                &mut ask,
            );
            assert_eq!(ask.1, asked, "{code}");
            let word = outcome.rejected[0].why.to_string();
            assert_eq!(
                word,
                if code == "no-fit" {
                    "plan:no-fit".to_owned()
                } else {
                    format!("plan:{code}")
                }
            );
        }
    }

    fn rejecting(whys: &[Reason]) -> Outcome {
        Outcome {
            picked: None,
            machine_picked: None,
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
            room_bytes: None,
            ctx_fits: None,
        }
    }

    /// The class a pick without a row ends in is the one reason its considered rejections share;
    /// rows left out by policy do not decide it, a model with only such rows is named-only, and
    /// mixed reasons are a lack of room. Mutant: a class that counts the unverified row.
    #[test]
    fn a_pick_with_no_row_ends_in_the_class_its_rejections_share() {
        use Reason::{NotInRepo, OfflineUncached, Unverified};
        let cases = [
            (vec![NotInRepo, NotInRepo, Unverified], Why::NotInRepo),
            (vec![OfflineUncached, OfflineUncached], Why::Offline),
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

    /// The rows a `usage` refusal offers instead of the count asked: the fewest a file was
    /// trained to (every row takes it); a `no-fit` refusal's rows are the rejection's own
    /// ([`Outcome::nearest_refusal`]), and a refusal in another class offers none. Mutant: the
    /// fold taking the most.
    #[test]
    fn the_offers_are_the_fewest_trained_and_each_rows_cause() {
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
                limit: Some(2048),
                causes: walk
                    .iter()
                    .map(|(code, rows)| (MODEL.rows[0].variant, format!("{code} at {rows:?}")))
                    .collect(),
            }
        );
        assert_eq!(Offers::default().limit, None);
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
