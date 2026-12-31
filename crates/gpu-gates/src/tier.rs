//! The fixture tier: which file a gate runs on, and which of its clauses that
//! file can answer.
//!
//! `BLOOMERY_TIER` is `real` (unset means the same: the files the model
//! profiles name) or `fixture` (the small files `fixture generate` writes,
//! one directory a family; `tools/ref/ref-paths.sh` resolves the file and
//! `tools/box.sh` exports it as `BLOOMERY_REF_MODEL`). This module owns the
//! one read of the variable in the crates, the rule of which clauses a tier
//! runs, and the check that a fixture-tier run opened a fixture.
//!
//! A clause is one verdict a gate prints. It carries exactly one [`Tag`]:
//!
//! - [`Tag::SelfConsistency`]: two arms of the engine under one plan agree
//!   (eager and replay, step and prefill, verify and plain). The weights do
//!   not matter, so a fixture answers it.
//! - [`Tag::Oracle`]: a comparison with a reference engine's output on the
//!   real file.
//! - [`Tag::FileBound`]: a clause that reads the real file's content (its
//!   text behaviour, its tokenizer ids, an accepted-draft count).
//! - [`Tag::Scale`]: a clause that needs the real shapes (node counts,
//!   queue saturation, capacity, page faults).
//! - [`Tag::FixtureOracle`]: a comparison with a reference engine's output on
//!   the fixture file (ik's sets dumped on that fixture). It opens its set
//!   through [`fixture_set`].
//! - [`Tag::NoCardLayer`]: a clause that reads a routed stack a card launch
//!   reads, on a fixture variant none of whose routed layers has one
//!   ([`card_clause`]). The real tier runs it; the fixture tier leaves it to
//!   the real tier, by name.
//! - [`Tag::NoHostLayer`]: a clause that reads the NVMe tier's paged experts, on
//!   a file whose routed layers that stay on the host are too few for the tier
//!   to page any ([`host_clause`]). The real tier runs it; the fixture tier
//!   leaves it to the real tier, by name.
//! - [`Tag::NoLayoutLayer`]: a clause that reads a layer layout of which the file
//!   it opens holds no layer ([`layout_clause`]). The real tier runs it; the
//!   fixture tier leaves it to the real tier, by name.
//! - [`Tag::NoCardRoom`]: a clause that needs more card bytes than the card in
//!   view has ([`room_clause`]). Neither tier runs it there; both leave it, by
//!   name, to a card with the room. The line is the deferral's own, the one
//!   the batch counts. A gate whose arm runs on a stage card and an expert tier
//!   card asks the view for them before it plans ([`two_cards_lack`]) and the
//!   stage card for the union its reference holds ([`union_lack`]), and leaves
//!   every clause of the arm by name when either lacks ([`defer_for_room`]).
//! - [`Tag::NoSidecarPlan`]: a clause that reads the r8 sidecar on a load whose
//!   plan reserves an NVMe tier arena ([`sidecar_clause`]): the arena's fills
//!   read the source's bytes and the load refuses the pair. Neither tier runs
//!   it there; both leave it, by name, to a host whose plan reserves none.
//! - [`Tag::NoNativeFp4`]: a clause that reads the native FP4 activation columns, on a build
//!   without the native FP4 product ([`native_fp4_clause`]): there are no columns to read. Neither
//!   tier runs it there; both leave it, by name, to a build with the product.
//!
//! The `real` tier runs every clause except the fixture's oracle comparisons,
//! tagged or not: nothing changes for a gate that declares no tags. Each of
//! those is a [`FIXTURE_ONLY`] line. The `fixture` tier runs the
//! self-consistency clauses and the fixture's oracle comparisons (each a
//! [`FIXTURE_ORACLE`] line) and defers the others, each deferral a
//! [`DEFERRED`] line; the batch runner (`tools/gate-batch.sh`) counts the
//! deferral lines. A clause with no tag in the fixture tier is a named error,
//! never a clause that quietly ran or quietly did not. A gate that declares
//! fixture-oracle clauses closes with [`expect_fixture_oracle`], which holds
//! the count its tier decided to the count the gate declares.

use std::fmt::{self, Debug};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use bloomery_levers::{CARD_BUDGET, CardBudget, Levers};
use gguf::Split;
use model::fixture::KEY_CARD_BUDGET;
use model::placement::PlanLevers;
use refset::RefError;
use refset::family::Family;

use crate::{GateError, verdict};

/// The variable the tier is read from.
pub const ENV: &str = "BLOOMERY_TIER";

/// A line that starts with this is a clause the fixture tier left to the real
/// tier. `tools/gate-batch.sh` counts these lines per item.
pub const DEFERRED: &str = "deferred(real)";

/// A line that starts with this is a [`Tag::FixtureOracle`] clause the real
/// tier left to the fixture tier.
pub const FIXTURE_ONLY: &str = "fixture-only(oracle)";

/// A line that starts with this is a [`Tag::FixtureOracle`] clause the fixture
/// tier ran.
pub const FIXTURE_ORACLE: &str = "fixture-oracle";

/// The key the generator writes into every fixture's header.
pub const VERSION_KEY: &str = "bloomery.fixture.version";

/// The key the generator writes into a file that holds only some of the
/// planned tensors; the engine must not run such a file.
pub const SUBSET_KEY: &str = "bloomery.fixture.subset";

/// Which tier a gate runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// The files the model profiles name; every clause runs but the
    /// fixture's oracle comparisons.
    Real,
    /// A generated small file; the self-consistency clauses and the fixture's
    /// oracle comparisons run.
    Fixture,
}

/// What a clause answers (the module doc names the nine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    /// Two arms of the engine under one plan agree.
    SelfConsistency,
    /// A comparison with a reference engine's output on the real file.
    Oracle,
    /// A clause bound to the real file's content.
    FileBound,
    /// A clause that needs the real shapes.
    Scale,
    /// A comparison with a reference engine's output on the fixture file (ik's
    /// sets dumped on that fixture).
    FixtureOracle,
    /// A clause that reads a routed stack a card launch reads, on a fixture
    /// variant none of whose routed layers has one: the clause has no input
    /// there, and the real file (which has them) answers it.
    NoCardLayer,
    /// A clause that reads the NVMe tier's paged experts, on a file whose routed layers that stay on
    /// the host are too few for the tier to page any: the clause has no input there, and the real
    /// file answers it.
    NoHostLayer,
    /// A clause that reads a layer layout of which the file it opens holds no layer: the clause
    /// has no input there, and a file that has one answers it.
    NoLayoutLayer,
    /// A clause that needs more card bytes than the card in view has: the clause has no room
    /// there, in either tier, and a card with the room answers it.
    NoCardRoom,
    /// A clause that reads the r8 sidecar on a load whose plan reserves an NVMe tier arena, whose
    /// fills read the source's bytes: the clause has no input there, in either tier, and a host
    /// whose plan reserves no arena answers it.
    NoSidecarPlan,
    /// A clause that reads the native FP4 activation columns, on a build without the native FP4
    /// product (`bloomery_gpu::NATIVE_FP4`): no load holds the columns, so the clause has no input
    /// there, in either tier, and a build with the product answers it.
    NoNativeFp4,
}

impl Tag {
    /// Every tag, in the order the module doc names them.
    pub const ALL: [Tag; 11] = [
        Tag::SelfConsistency,
        Tag::Oracle,
        Tag::FileBound,
        Tag::Scale,
        Tag::FixtureOracle,
        Tag::NoCardLayer,
        Tag::NoHostLayer,
        Tag::NoLayoutLayer,
        Tag::NoCardRoom,
        Tag::NoSidecarPlan,
        Tag::NoNativeFp4,
    ];

    /// The tag's name as a [`DEFERRED`] line prints it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Tag::SelfConsistency => "self-consistency",
            Tag::Oracle => "oracle",
            Tag::FileBound => "file-bound",
            Tag::Scale => "scale",
            Tag::FixtureOracle => "fixture-oracle",
            Tag::NoCardLayer => "no-card-layer",
            Tag::NoHostLayer => "no-host-layer",
            Tag::NoLayoutLayer => "no-layout-layer",
            Tag::NoCardRoom => "no-card-room",
            Tag::NoSidecarPlan => "no-sidecar-plan",
            Tag::NoNativeFp4 => "no-native-fp4",
        }
    }
}

/// What a tier does with one clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The gate runs the clause.
    Run,
    /// The clause is left to the real tier, or to a card with the room
    /// ([`Tag::NoCardRoom`]).
    Deferred(Tag),
    /// The clause is a [`Tag::FixtureOracle`] one, which only the fixture
    /// tier can answer.
    FixtureOnly,
}

impl Decision {
    /// The line a gate prints for this decision of `clause`, which declares
    /// `tag`: the clause's [`DEFERRED`] line, its [`FIXTURE_ONLY`] line, or
    /// its [`FIXTURE_ORACLE`] line when the fixture tier runs it; `None` for a
    /// clause that runs without one.
    #[must_use]
    pub fn line(self, clause: &str, tag: Option<Tag>) -> Option<String> {
        match (self, tag) {
            (Decision::Run, Some(Tag::FixtureOracle)) => Some(fixture_oracle_line(clause)),
            (Decision::Run, _) => None,
            (Decision::Deferred(tag), _) => Some(deferred_line(clause, tag)),
            (Decision::FixtureOnly, _) => Some(fixture_only_line(clause)),
        }
    }
}

/// Why the tier refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TierError {
    /// `BLOOMERY_TIER` is neither `real` nor `fixture`.
    BadValue(String),
    /// A clause with no tag in the fixture tier.
    Untagged(String),
    /// The fixture tier opened a file whose header has no
    /// [`VERSION_KEY`]: a real file, or one this generator did not write.
    NotFixture(String),
    /// The fixture tier opened a file that holds only a subset of the
    /// planned tensors ([`SUBSET_KEY`]).
    SubsetFile(String),
}

impl fmt::Display for TierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TierError::BadValue(v) => {
                write!(f, "{ENV} is real or fixture (unset: real), got {v:?}")
            }
            TierError::Untagged(clause) => write!(
                f,
                "the clause {clause:?} declares no tag: under {ENV}=fixture every clause is one of \
                 {} (crates/gpu-gates/src/tier.rs)",
                Tag::ALL.map(Tag::name).join(", ")
            ),
            TierError::NotFixture(path) => write!(
                f,
                "{ENV}=fixture, but {path} has no {VERSION_KEY} key: it is not a fixture file, and \
                 the fixture tier never opens a real one"
            ),
            TierError::SubsetFile(path) => write!(
                f,
                "{ENV}=fixture, but {path} carries {SUBSET_KEY}: it holds only some of the planned \
                 tensors, and the engine must not run it"
            ),
        }
    }
}

impl std::error::Error for TierError {}

impl Tier {
    /// The tier a value of `BLOOMERY_TIER` names; unset and empty are
    /// [`Tier::Real`], as in the shell scripts (`${BLOOMERY_TIER:-real}`).
    ///
    /// # Errors
    /// [`TierError::BadValue`] for any other value.
    pub fn parse(value: Option<&str>) -> Result<Tier, TierError> {
        match value {
            None | Some("" | "real") => Ok(Tier::Real),
            Some("fixture") => Ok(Tier::Fixture),
            Some(other) => Err(TierError::BadValue(other.to_string())),
        }
    }

    /// The tier `BLOOMERY_TIER` names in this process.
    ///
    /// # Errors
    /// [`TierError::BadValue`] for a value that is not UTF-8 or not a tier.
    pub fn from_env() -> Result<Tier, TierError> {
        match std::env::var_os(ENV) {
            None => Ok(Tier::Real),
            Some(v) => match v.to_str() {
                Some(s) => Tier::parse(Some(s)),
                None => Err(TierError::BadValue(v.to_string_lossy().into_owned())),
            },
        }
    }

    /// The tier's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Tier::Real => "real",
            Tier::Fixture => "fixture",
        }
    }

    /// Whether this tier runs a clause carrying `tag`. A [`Tag::NoCardRoom`], [`Tag::NoSidecarPlan`]
    /// or [`Tag::NoNativeFp4`] clause is run by neither: its tag says the machine lacks what the
    /// clause reads, whatever the tier.
    #[must_use]
    pub fn runs(self, tag: Tag) -> bool {
        match self {
            Tier::Real => !matches!(
                tag,
                Tag::FixtureOracle | Tag::NoCardRoom | Tag::NoSidecarPlan | Tag::NoNativeFp4
            ),
            Tier::Fixture => matches!(tag, Tag::SelfConsistency | Tag::FixtureOracle),
        }
    }

    /// What this tier does with `clause`, which declares `tag` (`None`: no
    /// tag). The real tier runs every clause but a fixture-oracle one, which
    /// it leaves to the fixture tier. The fixture tier runs a self-consistency
    /// or fixture-oracle clause, defers the others, and refuses an untagged
    /// one. A [`Tag::NoCardRoom`], [`Tag::NoSidecarPlan`] or [`Tag::NoNativeFp4`] clause is deferred
    /// in both tiers.
    ///
    /// # Errors
    /// [`TierError::Untagged`] for a clause with no tag in the fixture tier.
    pub fn decide(self, clause: &str, tag: Option<Tag>) -> Result<Decision, TierError> {
        match (self, tag) {
            (Tier::Fixture, None) => Err(TierError::Untagged(clause.to_string())),
            (_, None) => Ok(Decision::Run),
            (_, Some(tag @ (Tag::NoCardRoom | Tag::NoSidecarPlan | Tag::NoNativeFp4))) => {
                Ok(Decision::Deferred(tag))
            }
            (_, Some(tag)) if self.runs(tag) => Ok(Decision::Run),
            // `runs` leaves only a fixture-oracle clause to the fixture tier.
            (Tier::Real, Some(_)) => Ok(Decision::FixtureOnly),
            (Tier::Fixture, Some(tag)) => Ok(Decision::Deferred(tag)),
        }
    }

    /// The gate's call for one clause: `Ok(true)` when it runs the clause,
    /// `Ok(false)` after printing the clause's [`DEFERRED`] or [`FIXTURE_ONLY`]
    /// line. A fixture-oracle clause the fixture tier runs prints its
    /// [`FIXTURE_ORACLE`] line first.
    ///
    /// # Errors
    /// As [`Tier::decide`].
    pub fn clause(self, clause: &str, tag: Option<Tag>) -> Result<bool, TierError> {
        let decision = self.decide(clause, tag)?;
        if let Some(line) = decision.line(clause, tag) {
            println!("{line}");
        }
        Ok(decision == Decision::Run)
    }

    /// The check that a run of this tier opened the kind of file it names,
    /// from the header's keys. The real tier looks at nothing; the fixture
    /// tier wants [`VERSION_KEY`] and refuses [`SUBSET_KEY`].
    ///
    /// # Errors
    /// [`TierError::NotFixture`] or [`TierError::SubsetFile`].
    pub fn check_file<'a>(
        self,
        path: &Path,
        keys: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), TierError> {
        if self == Tier::Real {
            return Ok(());
        }
        let (mut version, mut subset) = (false, false);
        for key in keys {
            version |= key == VERSION_KEY;
            subset |= key == SUBSET_KEY;
        }
        let shown = path.display().to_string();
        if !version {
            Err(TierError::NotFixture(shown))
        } else if subset {
            Err(TierError::SubsetFile(shown))
        } else {
            Ok(())
        }
    }
}

/// The line a fixture-tier gate prints for a clause it leaves to the real
/// tier: [`DEFERRED`], the tag, the clause.
#[must_use]
pub fn deferred_line(clause: &str, tag: Tag) -> String {
    format!("{DEFERRED} {}: {clause}", tag.name())
}

/// The line a real-tier gate prints for a [`Tag::FixtureOracle`] clause it
/// leaves to the fixture tier: [`FIXTURE_ONLY`], the clause.
#[must_use]
pub fn fixture_only_line(clause: &str) -> String {
    format!("{FIXTURE_ONLY}: {clause}")
}

/// The line a fixture-tier gate prints when it runs a [`Tag::FixtureOracle`]
/// clause: [`FIXTURE_ORACLE`], the clause.
#[must_use]
pub fn fixture_oracle_line(clause: &str) -> String {
    format!("{FIXTURE_ORACLE}: {clause}")
}

/// How many clauses were decided to run, to be left to the real tier and to
/// be left to the fixture tier, and how many of those that ran are
/// [`Tag::FixtureOracle`] clauses.
struct Tally {
    ran: AtomicUsize,
    left_to_real: AtomicUsize,
    left_to_fixture: AtomicUsize,
    fixture_oracle_ran: AtomicUsize,
}

impl Tally {
    const fn new() -> Tally {
        Tally {
            ran: AtomicUsize::new(0),
            left_to_real: AtomicUsize::new(0),
            left_to_fixture: AtomicUsize::new(0),
            fixture_oracle_ran: AtomicUsize::new(0),
        }
    }

    fn record(&self, decision: Decision) {
        let counter = match decision {
            Decision::Run => &self.ran,
            Decision::Deferred(_) => &self.left_to_real,
            Decision::FixtureOnly => &self.left_to_fixture,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// [`Tally::record`] of the decision on a clause that declares `tag`; a fixture-oracle clause
    /// that runs is counted in its own term as well.
    fn record_clause(&self, decision: Decision, tag: Tag) {
        self.record(decision);
        if decision == Decision::Run && tag == Tag::FixtureOracle {
            self.fixture_oracle_ran.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The fixture-oracle clauses decided to run.
    fn fixture_oracle_ran(&self) -> usize {
        self.fixture_oracle_ran.load(Ordering::Relaxed)
    }

    /// `(ran, left to the real tier, left to the fixture tier)`.
    fn counts(&self) -> (usize, usize, usize) {
        (
            self.ran.load(Ordering::Relaxed),
            self.left_to_real.load(Ordering::Relaxed),
            self.left_to_fixture.load(Ordering::Relaxed),
        )
    }
}

static TALLY: Tally = Tally::new();

/// Whether this process's tier runs the clause `name`, which carries `tag`; when it does not, the
/// clause's [`DEFERRED`] or [`FIXTURE_ONLY`] line is printed (the batch counts the first), and a
/// fixture-oracle clause the fixture tier runs prints its [`FIXTURE_ORACLE`] line. Every verdict a
/// gate prints is decided by one of these calls (the clause's function, or the sub-assertion that
/// compares with a reference), so a clause with no tag has no way to run: the tag is the call's
/// argument.
///
/// # Errors
/// [`TierError::BadValue`] for a `BLOOMERY_TIER` that is neither tier.
pub fn run_clause(name: &str, tag: Tag) -> Result<bool, GateError> {
    run_clause_in(
        Tier::from_env()?,
        name,
        tag,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`run_clause`] of its inputs: the tier, the tally the decision is counted in and the sink its
/// line is written to.
fn run_clause_in(
    tier: Tier,
    name: &str,
    tag: Tag,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    let decision = tier.decide(name, Some(tag))?;
    if let Some(line) = decision.line(name, Some(tag)) {
        writeln!(out, "{line}")?;
    }
    tally.record_clause(decision, tag);
    Ok(decision == Decision::Run)
}

/// A precondition that proves a clause is not vacuous (a flip landed, a tier slot was hit, a draft
/// token was accepted) and whose truth is a property of the file's content: `holds` is required
/// where the tier runs the premise, and not asserted where it defers (the fixture's uniform
/// routing reads 0 there, which proves nothing about the engine). The equality the premise guards
/// runs in both tiers.
///
/// # Errors
/// As [`run_clause`].
pub fn premise(name: &str, tag: Tag, holds: bool) -> Result<bool, GateError> {
    Ok(!run_clause(name, tag)? || holds)
}

/// A [`Tag::FileBound`] premise several clauses share, decided once per process: the first call
/// runs the clause (printing its [`DEFERRED`] line when this tier leaves it to the real one) and
/// caches the answer; every later call returns it without printing, so the premise counts once.
///
/// # Errors
/// As [`run_clause`].
pub fn premise_once(name: &'static str) -> Result<bool, GateError> {
    static SEEN: std::sync::Mutex<Vec<(&'static str, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().expect("the premise cache's lock");
    if let Some(&(_, runs)) = seen.iter().find(|(n, _)| *n == name) {
        return Ok(runs);
    }
    let runs = run_clause(name, Tag::FileBound)?;
    seen.push((name, runs));
    Ok(runs)
}

/// The card experts' clause `name` of a gate whose load holds the routed layers `card_readable`
/// says (some layer has all three stacks of a type a card launch reads). It is a self-consistency
/// clause, run in both tiers, except on a fixture variant (`BLOOMERY_FIXTURE_VARIANT`) none of
/// whose routed layers the card reads: there it declares [`Tag::NoCardLayer`] and the fixture tier
/// leaves it to the real tier, its [`DEFERRED`] line naming the tag. The premise is the file's
/// types, never the plan's placement, so a plan that put nothing on the card on a file the card
/// reads still runs the clause and fails it. `Ok(false)`: the clause was left, skip it.
///
/// # Errors
/// As [`run_clause`], or [`refset::RefError`] for a malformed `BLOOMERY_FIXTURE_VARIANT`.
pub fn card_clause(name: &str, card_readable: bool) -> Result<bool, GateError> {
    let variant = refset::fixture::selected()?.is_some();
    card_clause_in(
        Tier::from_env()?,
        variant && !card_readable,
        name,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`card_clause`] of its inputs: the tier, whether the file is a variant the card reads no
/// routed layer of, the tally and the sink.
fn card_clause_in(
    tier: Tier,
    no_card_layer: bool,
    name: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    input_clause_in(tier, no_card_layer, Tag::NoCardLayer, name, tally, out)
}

/// A self-consistency clause that reads an input the file may not have: it carries `absent_tag`
/// where `absent` holds in the fixture tier, and [`Tag::SelfConsistency`] everywhere else.
/// `Ok(false)`: the clause was left, skip it.
fn input_clause_in(
    tier: Tier,
    absent: bool,
    absent_tag: Tag,
    name: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    let tag = if absent && tier == Tier::Fixture {
        absent_tag
    } else {
        Tag::SelfConsistency
    };
    let runs = run_clause_in(tier, name, tag, tally, out)?;
    if runs || tag == absent_tag {
        Ok(runs)
    } else {
        Err(format!("the self-consistency clause {name:?} was deferred").into())
    }
}

/// The NVMe tier's clause `name` of a gate whose file keeps `host_enough` routed layers on the
/// host (the family's count over the placement its arms run: more than one, so the tier has
/// something to page). It is a self-consistency clause, run in both tiers, except on a fixture whose host
/// layers are too few: there it declares [`Tag::NoHostLayer`] and the fixture tier leaves it to
/// the real tier, its [`DEFERRED`] line naming the tag. The premise is the family's count, and it
/// approximates the plan's own paging condition: a file it admits whose
/// plan pages nothing fails the clause, loud, never deferred. A fixture variant exists to run
/// these clauses, so a variant that fails the premise is a named error. `Ok(false)`: the clause
/// was left, skip it.
///
/// # Errors
/// As [`run_clause`], [`refset::RefError`] for a malformed `BLOOMERY_FIXTURE_VARIANT`, or a
/// variant whose file keeps too few routed layers on the host.
pub fn host_clause(name: &str, host_enough: bool) -> Result<bool, GateError> {
    let variant = !host_enough && refset::fixture::selected()?.is_some();
    host_clause_in(
        Tier::from_env()?,
        host_enough,
        variant,
        name,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`host_clause`] of its inputs: the tier, whether the file keeps enough routed layers on the
/// host, whether a fixture variant is selected, the tally and the sink.
fn host_clause_in(
    tier: Tier,
    host_enough: bool,
    variant: bool,
    name: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    if tier == Tier::Fixture && !host_enough && variant {
        return Err(format!(
            "the clause {name:?} reads the NVMe tier's paged experts, and the selected fixture variant keeps too few routed layers on the host to page any"
        )
        .into());
    }
    input_clause_in(tier, !host_enough, Tag::NoHostLayer, name, tally, out)
}

/// The clause `name` of a gate that reads a layer layout, on a file that has a layer of it when
/// `holds` says so: the layers' own header, never the plan's placement. It is a self-consistency
/// clause, run in both tiers, except on a file with no layer of the layout in the fixture tier:
/// there it declares [`Tag::NoLayoutLayer`] and the fixture tier leaves it to the real tier, its
/// [`DEFERRED`] line naming the tag. The real tier runs it whatever `holds` says. `Ok(false)`:
/// the clause was left, skip it.
///
/// # Errors
/// As [`run_clause`].
pub fn layout_clause(name: &str, holds: bool) -> Result<bool, GateError> {
    layout_clause_in(
        Tier::from_env()?,
        holds,
        name,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`layout_clause`] of its inputs: the tier, whether the file holds a layer of the layout, the
/// tally and the sink.
fn layout_clause_in(
    tier: Tier,
    holds: bool,
    name: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    input_clause_in(tier, !holds, Tag::NoLayoutLayer, name, tally, out)
}

/// The clause `name` of a gate that needs card bytes: a self-consistency clause, run in both tiers,
/// when `room_enough` says the card in view has them. When it does not, the clause declares
/// [`Tag::NoCardRoom`] and both tiers leave it, its [`DEFERRED`] line naming the tag (the line the
/// batch counts), so a card too small for it is a named deferral and never a red or a silent skip.
/// `room_enough` is a fact the caller derives from the card and the load, never from a failed load:
/// an out-of-memory that a card with the room raises stays red. `Ok(false)`: the clause was left,
/// skip it.
///
/// # Errors
/// As [`run_clause`].
pub fn room_clause(name: &str, room_enough: bool) -> Result<bool, GateError> {
    room_clause_in(
        Tier::from_env()?,
        room_enough,
        name,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`room_clause`] of its inputs: the tier, whether the card has the room, the tally and the sink.
fn room_clause_in(
    tier: Tier,
    room_enough: bool,
    name: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    let tag = if room_enough {
        Tag::SelfConsistency
    } else {
        Tag::NoCardRoom
    };
    let runs = run_clause_in(tier, name, tag, tally, out)?;
    if runs || tag == Tag::NoCardRoom {
        Ok(runs)
    } else {
        Err(format!("the self-consistency clause {name:?} was deferred").into())
    }
}

/// Declare the self-consistency clause `name`, which reads the r8 sidecar, and run it when
/// `carried` says the load's plan reserves no NVMe tier arena (`HostTotals::nvme_arena_bytes` is
/// 0, so the host leg reads the sidecar through its mapping). When it reserves one, the clause
/// declares [`Tag::NoSidecarPlan`] and both tiers leave it, its [`DEFERRED`] line naming the tag:
/// the load would refuse the pair by name (`GpuModel::nvme_tier`), which is the plan's fact, not
/// the clause's red. `carried` is read from the plan, never from a failed load. `Ok(false)`: the
/// clause was left, skip it.
///
/// # Errors
/// As [`run_clause`].
pub fn sidecar_clause(name: &str, carried: bool) -> Result<bool, GateError> {
    sidecar_clause_in(
        Tier::from_env()?,
        carried,
        name,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`sidecar_clause`] of its inputs: the tier, whether the plan carries the sidecar, the tally and
/// the sink.
fn sidecar_clause_in(
    tier: Tier,
    carried: bool,
    name: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    let tag = if carried {
        Tag::SelfConsistency
    } else {
        Tag::NoSidecarPlan
    };
    let runs = run_clause_in(tier, name, tag, tally, out)?;
    if runs || tag == Tag::NoSidecarPlan {
        Ok(runs)
    } else {
        Err(format!("the self-consistency clause {name:?} was deferred").into())
    }
}

/// Declare the self-consistency clause `name`, which reads the native FP4 activation columns, and
/// run it when `built` says the build has the native FP4 product (`bloomery_gpu::NATIVE_FP4`).
/// Without it no load holds the columns and the clause declares [`Tag::NoNativeFp4`]: both tiers
/// leave it, its [`DEFERRED`] line naming the tag. `built` is a fact of the build, never of a load:
/// a load that holds no column on a build with the product is the clause's red, not its deferral.
/// `Ok(false)`: the clause was left, skip it.
///
/// # Errors
/// As [`run_clause`].
pub fn native_fp4_clause(name: &str, built: bool) -> Result<bool, GateError> {
    native_fp4_clause_in(
        Tier::from_env()?,
        built,
        name,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`native_fp4_clause`] of its inputs: the tier, whether the build has the product, the tally and
/// the sink.
fn native_fp4_clause_in(
    tier: Tier,
    built: bool,
    name: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<bool, GateError> {
    let tag = if built {
        Tag::SelfConsistency
    } else {
        Tag::NoNativeFp4
    };
    let runs = run_clause_in(tier, name, tag, tally, out)?;
    if runs || tag == Tag::NoNativeFp4 {
        Ok(runs)
    } else {
        Err(format!("the self-consistency clause {name:?} was deferred").into())
    }
}

/// What a plan (b′) arm needs in view: a stage card and one expert tier card. The line that says
/// what lacks and what is in view when `in_view` cards are visible, `None` when both are.
#[must_use]
pub fn two_cards_lack_in(in_view: usize) -> Option<String> {
    (in_view < 2).then(|| {
        format!(
            "plan (b′) runs a stage card and an expert tier card, which takes two cards in view; \
             {in_view} in view"
        )
    })
}

/// [`two_cards_lack_in`] of the cards this process's driver counts.
///
/// # Errors
/// A driver that cannot be read.
#[cfg(feature = "gpu")]
pub fn two_cards_lack() -> Result<Option<String>, GateError> {
    Ok(two_cards_lack_in(bloomery_gpu::census()?.len()))
}

/// What a plan (b′) arm's reference needs of its stage card: the stage's experts and the tier's
/// together on the stage card alone. The line that says what lacks when `need` bytes (the plan's
/// values: the stage's dense, expert and cache bytes plus the tier's expert bytes) pass the `have`
/// usable bytes of the stage card `card`, `None` when they fit.
#[must_use]
pub fn union_lack(need: u64, have: u64, card: &str) -> Option<String> {
    (need > have).then(|| {
        format!(
            "the reference holds the stage's experts and the tier's on the stage card alone, which \
             takes {need} B (plan values); the stage card {card} in view has {have} usable bytes"
        )
    })
}

/// The bytes a plan (b′) arm's reference holds on the stage card: the stage's dense, expert and
/// cache bytes and the tier card's expert bytes, as the plan counts them. `plan` is the plan of the
/// two cards, whose first card is the stage and whose second, when it has one, the tier.
#[must_use]
pub fn union_bytes(plan: &model::placement::Plan<'_>) -> u64 {
    let stage = &plan.cards[0];
    stage.dense_bytes
        + stage.expert_bytes
        + stage.kv_bytes
        + plan.cards.get(1).map_or(0, |tier| tier.expert_bytes)
}

/// [`union_lack`] of `plan`'s own values: [`union_bytes`] against the usable bytes of the stage card
/// the plan's machine holds, which is the card in view the plan resolved.
#[must_use]
pub fn union_lack_of(plan: &model::placement::Plan<'_>) -> Option<String> {
    let stage = &plan.machine.cards[0];
    union_lack(union_bytes(plan), stage.usable_bytes, &stage.name)
}

/// Refused unless `gpu`, which a load of `what` opened, is the visible card of rank `rank` by usable
/// bytes (`Pick::Rank`: 0 the stage card of plans (a) and (b′), 1 the expert tier card of plan
/// (b′)), the card the plan resolved and the open found. The proof that the load ran where its
/// plan put it, whatever the cards are called.
///
/// # Errors
/// A census that has no card of that rank, or a `gpu` that is another device.
#[cfg(feature = "gpu")]
pub fn opened_on_rank(what: &str, gpu: &bloomery_gpu::Gpu, rank: u8) -> Result<(), GateError> {
    use model::placement::workstation::{Pick, resolve};

    let want = resolve(&[Pick::Rank(rank)], &bloomery_gpu::census()?)?[0];
    let got = gpu.device_id()?;
    if want.device.is_some_and(|d| d.uuid == got.uuid) {
        return Ok(());
    }
    Err(format!(
        "the {what} opened on {} ({got}), not the visible card of rank {rank} by usable bytes ({}): \
         the plan's card",
        gpu.device_name()?,
        want.device
            .map_or_else(|| want.name.to_string(), |d| d.to_string())
    )
    .into())
}

/// The clauses `names` of an arm the card(s) in view cannot run, `why` the line that says what the
/// arm needs and what is in view ([`two_cards_lack`], [`union_lack`]): each is left by name
/// ([`Tag::NoCardRoom`]), in either tier, as [`room_clause`] leaves one, so the batch counts one
/// [`DEFERRED`] line a clause and the gate ends with nothing of the arm run and nothing red.
///
/// # Errors
/// As [`run_clause`].
pub fn defer_for_room(names: &[&str], why: &str) -> Result<(), GateError> {
    defer_for_room_in(
        Tier::from_env()?,
        names,
        why,
        &TALLY,
        &mut std::io::stdout().lock(),
    )
}

/// [`defer_for_room`] of its inputs: the tier, the tally and the sink.
fn defer_for_room_in(
    tier: Tier,
    names: &[&str],
    why: &str,
    tally: &Tally,
    out: &mut impl std::io::Write,
) -> Result<(), GateError> {
    writeln!(out, "no-card-room: {why}")?;
    for name in names {
        room_clause_in(tier, false, name, tally, out)?;
    }
    Ok(())
}

/// Whether any clause of this process was decided to run: a gate whose every clause was left by
/// name ([`defer_for_room`]) closes on its tally and prints no `PASSED` line.
#[must_use]
pub fn ran_any() -> bool {
    TALLY.counts().0 > 0
}

/// A self-consistency clause: it runs in both tiers, so a tier that deferred it is refused by name
/// here, never skipped.
///
/// # Errors
/// As [`run_clause`], or a tier that deferred a self-consistency clause.
pub fn sc(name: &str) -> Result<(), GateError> {
    if run_clause(name, Tag::SelfConsistency)? {
        Ok(())
    } else {
        Err(format!("the self-consistency clause {name:?} was deferred").into())
    }
}

/// Why a [`Tag::FixtureOracle`] clause could not open its set. Each case fails the gate by name;
/// none defers the clause.
#[derive(Debug)]
pub enum FixtureSetError {
    /// The family is not a fixture family: a real family's check cannot tell a set dumped from
    /// another generation of the fixture, so it would open one.
    NotFixtureFamily {
        clause: String,
        family: &'static str,
    },
    /// The set is not one of the family's.
    NotInFamily {
        clause: String,
        family: &'static str,
        set: String,
    },
    /// The set is not in place.
    Missing {
        clause: String,
        path: PathBuf,
        recipe: &'static str,
    },
    /// The family's check refused the set (stale, foreign, unfinished, malformed), or refused to
    /// name the fixture file it checks the set against.
    Refused {
        clause: String,
        error: Box<RefError>,
        recipe: &'static str,
    },
}

impl FixtureSetError {
    /// The family's refusal, for a set it refused.
    #[must_use]
    pub fn cause(&self) -> Option<&RefError> {
        match self {
            FixtureSetError::Refused { error, .. } => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl fmt::Display for FixtureSetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FixtureSetError::NotFixtureFamily { clause, family } => write!(
                f,
                "fixture oracle {clause}: the {family} family is not a fixture family \
                 (refset's fx- families hold the sets dumped on a fixture)"
            ),
            FixtureSetError::NotInFamily {
                clause,
                family,
                set,
            } => write!(
                f,
                "fixture oracle {clause}: {set} is not a set of the {family} family"
            ),
            FixtureSetError::Missing {
                clause,
                path,
                recipe,
            } => write!(
                f,
                "fixture oracle {clause}: set {} missing; dump it with `{recipe}`",
                path.display()
            ),
            FixtureSetError::Refused {
                clause,
                error,
                recipe,
            } => match error.as_ref() {
                RefError::Stale { .. } => {
                    write!(
                        f,
                        "fixture oracle {clause}: stale set: {error}; dump it again with `{recipe}`"
                    )
                }
                RefError::Foreign { .. } => {
                    write!(
                        f,
                        "fixture oracle {clause}: foreign set: {error}; dump it again with `{recipe}`"
                    )
                }
                RefError::Unfinished { .. } => {
                    write!(
                        f,
                        "fixture oracle {clause}: unfinished set: {error}; dump it again with `{recipe}`"
                    )
                }
                RefError::Malformed { .. } => {
                    write!(f, "fixture oracle {clause}: malformed set: {error}")
                }
                RefError::Missing { .. } => {
                    write!(
                        f,
                        "fixture oracle {clause}: the fixture file is missing: {error}"
                    )
                }
                RefError::StubSet { .. } | RefError::StubDiffers { .. } => {
                    write!(f, "fixture oracle {clause}: a census refusal: {error}")
                }
            },
        }
    }
}

impl std::error::Error for FixtureSetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FixtureSetError::Refused { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// The set `set` of fixture `family` that the [`Tag::FixtureOracle`] clause `clause` compares
/// against, under [`crate::data_dir`] and checked by the family: the set's path, which the clause's
/// reader opens. See [`fixture_set_in`].
///
/// # Errors
/// As [`fixture_set_in`].
pub fn fixture_set(clause: &str, family: &Family, set: &str) -> Result<PathBuf, GateError> {
    Ok(fixture_set_in(&crate::data_dir(), clause, family, set)?)
}

/// The folder of the cut `profile`'s row of `tools/fixture-dirs.tsv` names: the fixture tier's
/// model, which no architecture's own fixture is. Prints the cut's `# fixture` line.
///
/// # Errors
/// [`refset::fixture::first_shard`]'s refusal, a first shard with no folder, or one whose fixture
/// line does not read.
pub fn cut(profile: &str) -> Result<PathBuf, GateError> {
    let first = refset::fixture::first_shard(profile)?;
    let folder = Path::new(&first)
        .parent()
        .ok_or_else(|| format!("{profile}: the cut's first shard {first} has no folder"))?;
    println!("  {}", refset::fixture::line(Path::new(&first))?.trim_end());
    Ok(folder.to_path_buf())
}

/// A set a clause reads only as its input ([`input_set`]): its name, its family and its path.
pub struct InputSet<'a> {
    pub name: &'a str,
    pub family: &'static Family,
    pub path: PathBuf,
}

/// The set a clause reads only as its input, the ids it feeds or the rows it replays, never as an
/// oracle, in this process's tier: `real` in the real tier; in the fixture tier `mirror`, the real
/// set's mirror dumped on the fixture for the same ids, through [`fixture_set`] (missing, stale,
/// foreign or unfinished ends the gate by name). The fixture tier never opens the real set.
///
/// # Errors
/// In the fixture tier, a real set with no mirror or [`fixture_set`]'s refusal.
pub fn input_set<'a>(
    clause: &str,
    (name, family): (&'a str, &'static Family),
    mirror: Option<(&'static str, &'static Family)>,
) -> Result<InputSet<'a>, GateError> {
    match Tier::from_env()? {
        Tier::Real => Ok(InputSet {
            name,
            family,
            path: family.path(name),
        }),
        Tier::Fixture => {
            let (name, family) = mirror
                .ok_or_else(|| format!("{clause}: the set {name} has no mirror on the fixture"))?;
            let path = fixture_set(clause, family, name)?;
            Ok(InputSet { name, family, path })
        }
    }
}

/// [`fixture_set`] under `data_dir`. The set is resolved as the family's [`Family::path_in`] does,
/// then opened through the family's check ([`Family::check_set`]): the file it was dumped from,
/// the generation of that file (`# fixture`), the ik build and the completion trailer. A set that
/// is not there, or that the check refuses, ends the gate; it never defers the clause.
///
/// # Errors
/// [`FixtureSetError`]: the family is not a fixture family, the set is not the family's, it is not
/// in place, or the family refused it.
pub fn fixture_set_in(
    data_dir: &Path,
    clause: &str,
    family: &Family,
    set: &str,
) -> Result<PathBuf, FixtureSetError> {
    let clause = clause.to_string();
    if !family.identity.on_fixture() {
        return Err(FixtureSetError::NotFixtureFamily {
            clause,
            family: family.name,
        });
    }
    if !family.sets.contains(&set) {
        return Err(FixtureSetError::NotInFamily {
            clause,
            family: family.name,
            set: set.to_string(),
        });
    }
    let path = family.path_in(data_dir, set);
    let recipe = family.recipe;
    if !path.exists() {
        return Err(FixtureSetError::Missing {
            clause,
            path,
            recipe,
        });
    }
    match family.check_set(&path) {
        Ok(_) => Ok(path),
        Err(RefError::Missing { path: at, .. }) if at.starts_with(&path) => {
            Err(FixtureSetError::Missing {
                clause,
                path,
                recipe,
            })
        }
        Err(error) => Err(FixtureSetError::Refused {
            clause,
            error: Box::new(error),
            recipe,
        }),
    }
}

/// The levers a gate parses (`bloomery_levers::at_main`): `real`, and in the fixture tier the card
/// budget too — the fixture's runner exports the header's budget, which [`plan_levers`] then holds
/// equal to the header's.
///
/// # Errors
/// A `BLOOMERY_TIER` that is neither tier.
pub fn acts_on(real: &[&'static str]) -> Result<Vec<&'static str>, GateError> {
    Ok(acts_in(Tier::from_env()?, real))
}

/// [`acts_on`] of its two inputs: the tier and the real tier's levers.
#[must_use]
pub fn acts_in(tier: Tier, real: &[&'static str]) -> Vec<&'static str> {
    let mut levers = real.to_vec();
    if tier == Tier::Fixture && !levers.contains(&CARD_BUDGET) {
        levers.push(CARD_BUDGET);
    }
    levers
}

/// The clauses decided so far in this process: how many ran and how many were left to the real
/// tier, as the gate's closing line prints them.
#[must_use]
pub fn tally() -> (usize, usize) {
    let (ran, left, _) = TALLY.counts();
    (ran, left)
}

/// The check that every [`Tag::FixtureOracle`] clause a gate declares was decided: `declared` is
/// the count the gate states beside its clauses. In the fixture tier it is held equal to the
/// fixture-oracle clauses that ran (their [`FIXTURE_ORACLE`] lines), in the real tier to the
/// clauses left to the fixture tier (the [`FIXTURE_ONLY`] lines), so a clause
/// that did not run, or one the gate does not declare, ends the gate by name instead of passing
/// as one clause fewer or more. Equal counts print nothing; the gate prints its [`tally_line`]
/// as it does without the check.
///
/// # Errors
/// A count that differs from `declared`, naming the gate and both counts; a `BLOOMERY_TIER` that
/// is neither tier.
pub fn expect_fixture_oracle(gate: &str, declared: usize) -> Result<(), GateError> {
    expect_fixture_oracle_in(Tier::from_env()?, gate, declared, &TALLY)
}

/// [`expect_fixture_oracle`] of its inputs: the tier, the gate's name, its declared count and the
/// tally the decisions were counted in.
fn expect_fixture_oracle_in(
    tier: Tier,
    gate: &str,
    declared: usize,
    tally: &Tally,
) -> Result<(), GateError> {
    let (counted, which) = match tier {
        Tier::Fixture => (tally.fixture_oracle_ran(), "ran in the fixture tier"),
        Tier::Real => (tally.counts().2, "left to the fixture tier"),
    };
    if counted == declared {
        return Ok(());
    }
    let cause = if counted < declared {
        "a clause did not run"
    } else {
        "a clause is not declared"
    };
    Err(format!(
        "{gate}: {counted} fixture-oracle clauses {which}, the gate declares {declared} — {cause}"
    )
    .into())
}

/// The gate's closing line of the tally: `clauses: N ran, M left to the real tier`, and
/// `, K left to the fixture tier` after it when K is not 0.
#[must_use]
pub fn tally_line() -> String {
    let (ran, left, fixture) = TALLY.counts();
    tally_text(ran, left, fixture)
}

/// [`tally_line`] of its three counts.
#[must_use]
pub fn tally_text(ran: usize, left_to_real: usize, left_to_fixture: usize) -> String {
    let mut line = format!("clauses: {ran} ran, {left_to_real} left to the real tier");
    if left_to_fixture > 0 {
        line.push_str(&format!(", {left_to_fixture} left to the fixture tier"));
    }
    line
}

/// The move proof of one derived value: in the real tier the value beside the literal it replaced,
/// and whether they are equal; in the fixture tier the derived value beside the real file's, with
/// no verdict (the fixture's shape differs by construction).
pub fn witness<T: PartialEq + Debug>(name: &str, derived: T, real: T) -> bool {
    match Tier::from_env() {
        Ok(Tier::Fixture) => {
            println!("derived {name} = {derived:?} (the real file's {real:?})");
            true
        }
        _ => {
            let ok = derived == real;
            println!(
                "move proof {name}: derived {derived:?}, the old literal {real:?} {}",
                verdict(ok)
            );
            ok
        }
    }
}

/// A fixture header's card budget as the fixture tier plans under it: the recorded cap, and the
/// bytes the card the fixture tier plans on sets aside past the card the cap was planned on (the
/// family's `card_set_aside`), which a plan on that card holds beside the cap so the card keeps
/// the experts the cap proves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeaderBudget {
    pub recorded: u64,
    pub card_set_aside: u64,
}

/// The recorded single-card budget, re-planned before a fixture gate can use it — a trunk's on
/// its own file, a variant's on the variant's (its requant recorded the planner's cap for it, so
/// a variant still holding its trunk's budget is stale like a trunk whose plan moved) — with what
/// the fixture tier's card sets aside past the family's.
///
/// # Errors
/// A malformed budget, an unknown fixture family, a planned family's file the planner refuses,
/// a stale planned budget (a variant's names the requant that fixes it), or the family's
/// set-aside on the fixture tier's card.
pub fn header_budget(split: &Split) -> Result<Option<HeaderBudget>, GateError> {
    let Some(value) = split.value(KEY_CARD_BUDGET) else {
        return Ok(None);
    };
    let path = split.shard_path(0).expect("a split has a first shard");
    let recorded = value.as_u64().filter(|&b| b > 0).ok_or_else(|| {
        format!(
            "{}: {KEY_CARD_BUDGET} holds {value:?}, not a positive u64",
            path.display()
        )
    })?;
    let mut card_set_aside = 0;
    if split.value(VERSION_KEY).is_some() {
        let variant = split
            .value(model::fixture::KEY_VARIANT)
            .and_then(gguf::Value::as_str);
        let spec = split
            .architecture()
            .and_then(model::arch::registry::fixture_spec)
            .ok_or_else(|| {
                format!(
                    "{}: no fixture spec for {:?}",
                    path.display(),
                    split.architecture()
                )
            })?;
        if let model::fixture::CardBudget::Planned(planner) = spec.card_budget {
            card_set_aside = planned(&planner, split, path, recorded, variant, spec.arch)?;
        }
    }
    Ok(Some(HeaderBudget {
        recorded,
        card_set_aside,
    }))
}

/// What the family's plan of `split` sets aside on the fixture tier's card ([`fixture_card`]) past
/// its own; 0 in the real tier, which plans under the caller's lever.
#[cfg(feature = "gpu")]
fn on_fixture_card(planner: &model::fixture::Budget, split: &Split) -> Result<u64, GateError> {
    match (Tier::from_env()?, planner.card_set_aside) {
        (Tier::Fixture, Some(set_aside)) => Ok(set_aside(split, fixture_card()?)?),
        _ => Ok(0),
    }
}

/// A build with no device has no fixture tier card to plan on.
#[cfg(not(feature = "gpu"))]
fn on_fixture_card(_: &model::fixture::Budget, _: &Split) -> Result<u64, GateError> {
    Ok(0)
}

/// A planned family's `recorded` budget of `split` (first shard `path`; `variant` its tag, if a
/// variant of the family whose model profile is `profile` — its fixture's architecture, the word
/// `just fixture-requant` takes) re-planned ([`model::fixture::check_budget`]), a stale one named
/// with the step that fixes it, and what the fixture tier's card sets aside past the family's
/// ([`on_fixture_card`]).
fn planned(
    planner: &model::fixture::Budget,
    split: &Split,
    path: &Path,
    recorded: u64,
    variant: Option<&str>,
    profile: &str,
) -> Result<u64, GateError> {
    let check = if variant.is_some() {
        model::fixture::check_budget_variant
    } else {
        model::fixture::check_budget
    };
    check(planner, split, recorded)
        .map_err(|e| fixture_budget_error(path, recorded, e, variant, profile))?;
    Ok(on_fixture_card(planner, split).map_err(|e| format!("{}: {e}", path.display()))?)
}

fn fixture_budget_error(
    path: &Path,
    budget: u64,
    error: model::fixture::FixtureError,
    variant: Option<&str>,
    profile: &str,
) -> String {
    match (&error, variant) {
        (model::fixture::FixtureError::BudgetMismatch(_), Some(tag)) => format!(
            "{}: variant {tag} records a stale budget {budget}: a variant's card budget is \
             planned on its own file; {error}; make the variant again: just fixture-requant \
             {profile} {tag}",
            path.display()
        ),
        (model::fixture::FixtureError::BudgetMismatch(_), None) => format!(
            "{}: stale recorded fixture budget {budget}: {error}; regenerate the fixture using \
             docs/contrib/local-check.md, 'When a recorded fixture budget is stale'",
            path.display()
        ),
        (_, Some(tag)) => format!("{}: variant {tag}: {error}", path.display()),
        (_, None) => format!("{}: {error}", path.display()),
    }
}

/// The plan's levers: the real tier's are the caller's (`BLOOMERY_CARD_BUDGET`, unset: none, as
/// every gate had them); the fixture tier's budget is the one the generator recorded in the header
/// — the budget that puts half the experts on the card of every card-eligible layer — plus what
/// the fixture tier's card sets aside past the card it was planned on ([`HeaderBudget`]) and
/// `extra`, the card bytes the load reserves out of the same budget past the header's plan (a
/// draft's `card_bytes`, the stores' page rounding; 0 for neither). A budget lever the caller set that is not the
/// recorded value — another value, or one per card — is refused by name, never planned under.
/// The router rank `BLOOMERY_EXPERT_RANK` names, when the caller acts on it, rides along in either
/// tier.
///
/// # Errors
/// An invalid tier, an error from [`header_budget`], an error from [`budget_levers`], or a rank
/// file that is not a rank.
pub fn plan_levers(split: &Split, levers: &Levers, extra: u64) -> Result<PlanLevers, GateError> {
    let budget = budget_levers(
        Tier::from_env()?,
        header_budget(split)?,
        levers.card_budget(),
        extra,
    )?;
    let parsed = PlanLevers::from_levers(levers)?;
    Ok(PlanLevers {
        expert_rank: parsed.expert_rank,
        card_experts_cap: parsed.card_experts_cap,
        ..budget
    })
}

/// [`plan_levers`] of its three inputs: the tier, the header's budget and the caller's lever.
///
/// # Errors
/// The fixture tier's missing header budget, a lever that names another budget (another value,
/// or one per card), or a header budget plus its card's set-aside and the load's reservation that
/// overflows u64.
pub fn budget_levers(
    tier: Tier,
    header: Option<HeaderBudget>,
    lever: CardBudget,
    extra: u64,
) -> Result<PlanLevers, GateError> {
    match tier {
        Tier::Real => Ok(PlanLevers {
            card_budget_bytes: lever,
            ..PlanLevers::default()
        }),
        Tier::Fixture => {
            let header =
                header.ok_or_else(|| format!("the fixture header has no {KEY_CARD_BUDGET}"))?;
            match lever {
                CardBudget::Unset => {}
                CardBudget::Every(l) if l == header.recorded => {}
                l => {
                    return Err(format!(
                        "BLOOMERY_CARD_BUDGET={l} and the fixture's {KEY_CARD_BUDGET} is {}: \
                         the fixture tier plans under the header's one budget",
                        header.recorded
                    )
                    .into());
                }
            }
            let budget = header
                .recorded
                .checked_add(header.card_set_aside)
                .and_then(|b| b.checked_add(extra))
                .ok_or_else(|| {
                    format!(
                        "fixture budget {} plus the card's set-aside {} and the load's \
                         reservation {extra} overflows u64",
                        header.recorded, header.card_set_aside
                    )
                })?;
            Ok(PlanLevers {
                card_budget_bytes: CardBudget::Every(budget),
                ..PlanLevers::default()
            })
        }
    }
}

/// The card a plan is made on, and the machine's usable bytes with it. The real tier keeps what
/// the gates had (`real`: the 3090's bytes on the card the runner put in view). The fixture tier
/// resolves `a` against this process's devices (`--place a`): the largest visible card as the
/// device reports itself, its free bytes included.
///
/// # Errors
/// `a` finding no card.
#[cfg(feature = "gpu")]
pub fn card(
    real: impl FnOnce() -> Result<model::placement::workstation::CardSpec, GateError>,
) -> Result<model::placement::workstation::CardSpec, GateError> {
    match Tier::from_env()? {
        Tier::Real => real(),
        Tier::Fixture => fixture_card(),
    }
}

/// The fixture tier's card: `a` resolved against this process's devices once, the tier nodes
/// `BLOOMERY_TIER_NODES` names (a node 0 child's) left out.
#[cfg(feature = "gpu")]
fn fixture_card() -> Result<model::placement::workstation::CardSpec, GateError> {
    use model::placement::workstation::CardSpec;
    use std::sync::OnceLock;

    static A: OnceLock<CardSpec> = OnceLock::new();
    if let Some(c) = A.get() {
        return Ok(*c);
    }
    let specs = crate::generate::Place::A
        .on_with(
            &crate::gpu_census::census()?,
            &bloomery_levers::card_budget()?,
            &bloomery_levers::card_margin()?,
            &[],
        )?
        .card_specs()?;
    let card = *specs.first().ok_or("--place a resolved to no card")?;
    Ok(*A.get_or_init(|| card))
}

/// A census card as the real tier's plans hold it: a card of memory of its own with no free
/// reading and no holders, as the workstation literals the real tier's pins were made on, so its
/// plan moves with no other process's bytes; a unified card keeps its free reading, the pool it
/// plans against (`workstation::unified_of`).
#[must_use]
pub fn real_card(
    spec: model::placement::workstation::CardSpec,
) -> model::placement::workstation::CardSpec {
    if spec.integrated {
        spec
    } else {
        model::placement::workstation::CardSpec {
            free_bytes: None,
            held_by: None,
            ..spec
        }
    }
}

/// The move proof of the card a plan is made on: the bytes it plans (total and the driver's
/// reserve) beside `RTX_3090`'s, the lookup every plan made before the card was derived, and on a
/// card of memory of its own no free reading and no holders, as the literal has. The real tier
/// requires them equal. The card's own facts are printed apart: its name and device, by which the
/// open finds it, whether it shares the host's memory (a unified card plans the pool its free
/// reading is) and its allocation granule.
// PIN(2026-10-31): was name, device, integrated, free and holders too; the card in view
// carries them, printed apart.
#[cfg(feature = "gpu")]
pub fn witness_card(derived: &model::placement::workstation::CardSpec) -> bool {
    use model::placement::workstation::{CardSpec, RTX_3090};

    let bytes = |c: &CardSpec| (c.total_bytes, c.driver_reserve_bytes);
    let mut ok = witness(
        "card bytes (total, driver reserve)",
        bytes(derived),
        bytes(&RTX_3090),
    );
    if !derived.integrated {
        ok &= witness(
            "a discrete card's free reading and holders",
            (derived.free_bytes, derived.held_by),
            (RTX_3090.free_bytes, RTX_3090.held_by),
        );
    }
    println!(
        "named difference: the card {:?} on {:?}, integrated {}, free {:?}, granule {} B; the old \
         literal's {:?}",
        derived.name,
        derived.device,
        derived.integrated,
        derived.free_bytes,
        derived.granule_bytes,
        RTX_3090.name
    );
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use refset::family::Identity;

    /// The eleven tags are the eleven kinds of clause the module doc names, once
    /// each, and every name prints as one word.
    #[test]
    fn eleven_tags_in_the_docs_order() {
        let names: Vec<&str> = Tag::ALL.iter().map(|t| t.name()).collect();
        assert_eq!(
            names,
            [
                "self-consistency",
                "oracle",
                "file-bound",
                "scale",
                "fixture-oracle",
                "no-card-layer",
                "no-host-layer",
                "no-layout-layer",
                "no-card-room",
                "no-sidecar-plan",
                "no-native-fp4"
            ]
        );
        assert!(names.iter().all(|n| !n.contains(' ')));
    }

    /// Unset and empty are the real tier, the two names are the two tiers,
    /// and anything else is refused with the value in the message.
    /// Mutant: `Some("")` read as a bad value, or `Fixture` for any other.
    #[test]
    fn the_variable_names_a_tier_or_is_refused() {
        assert_eq!(Tier::parse(None), Ok(Tier::Real));
        assert_eq!(Tier::parse(Some("")), Ok(Tier::Real));
        assert_eq!(Tier::parse(Some("real")), Ok(Tier::Real));
        assert_eq!(Tier::parse(Some("fixture")), Ok(Tier::Fixture));
        for bad in ["Fixture", "fixtures", "0", " real", "1"] {
            let e = Tier::parse(Some(bad)).expect_err(bad);
            assert_eq!(e, TierError::BadValue(bad.to_string()));
            assert!(e.to_string().contains(&format!("{bad:?}")), "{e}");
        }
    }

    /// The rule: the real tier runs every tag but the fixture's oracle, the card's lack of room, a
    /// plan that cannot carry the sidecar and a build without the native FP4 product, the fixture
    /// tier runs self-consistency and the fixture's oracle. Mutant: the real tier running
    /// `FixtureOracle`, `NoCardRoom`, `NoSidecarPlan` or `NoNativeFp4`, or the fixture tier `Oracle`.
    #[test]
    fn each_tier_runs_its_tags() {
        for tag in Tag::ALL {
            assert_eq!(
                Tier::Real.runs(tag),
                !matches!(
                    tag,
                    Tag::FixtureOracle | Tag::NoCardRoom | Tag::NoSidecarPlan | Tag::NoNativeFp4
                ),
                "real and {}",
                tag.name()
            );
            assert_eq!(
                Tier::Fixture.runs(tag),
                matches!(tag, Tag::SelfConsistency | Tag::FixtureOracle),
                "fixture and {}",
                tag.name()
            );
        }
    }

    /// A clause's fate in each tier, the eleven tags and an untagged clause:
    /// the real tier runs everything but a fixture-oracle clause, which it
    /// leaves to the fixture tier, and a no-card-room, no-sidecar-plan or
    /// no-native-fp4 clause, which it defers; the fixture tier runs self-consistency and
    /// fixture-oracle clauses, defers the others with their tag, and refuses
    /// an untagged one. Mutant: any cell changed.
    #[test]
    fn a_clauses_fate_in_each_tier() {
        let table = [
            (Tag::SelfConsistency, Decision::Run, Decision::Run),
            (Tag::Oracle, Decision::Run, Decision::Deferred(Tag::Oracle)),
            (
                Tag::FileBound,
                Decision::Run,
                Decision::Deferred(Tag::FileBound),
            ),
            (Tag::Scale, Decision::Run, Decision::Deferred(Tag::Scale)),
            (Tag::FixtureOracle, Decision::FixtureOnly, Decision::Run),
            (
                Tag::NoCardLayer,
                Decision::Run,
                Decision::Deferred(Tag::NoCardLayer),
            ),
            (
                Tag::NoHostLayer,
                Decision::Run,
                Decision::Deferred(Tag::NoHostLayer),
            ),
            (
                Tag::NoLayoutLayer,
                Decision::Run,
                Decision::Deferred(Tag::NoLayoutLayer),
            ),
            (
                Tag::NoCardRoom,
                Decision::Deferred(Tag::NoCardRoom),
                Decision::Deferred(Tag::NoCardRoom),
            ),
            (
                Tag::NoSidecarPlan,
                Decision::Deferred(Tag::NoSidecarPlan),
                Decision::Deferred(Tag::NoSidecarPlan),
            ),
            (
                Tag::NoNativeFp4,
                Decision::Deferred(Tag::NoNativeFp4),
                Decision::Deferred(Tag::NoNativeFp4),
            ),
        ];
        assert_eq!(table.len(), Tag::ALL.len());
        for (tag, real, fixture) in table {
            assert_eq!(Tier::Real.decide("c", Some(tag)), Ok(real), "{tag:?}");
            assert_eq!(Tier::Fixture.decide("c", Some(tag)), Ok(fixture), "{tag:?}");
        }
        assert_eq!(Tier::Real.decide("c", None), Ok(Decision::Run));
        assert_eq!(
            Tier::Fixture.decide("c", None),
            Err(TierError::Untagged("c".to_string()))
        );
    }

    /// What each decision prints: a deferral its [`DEFERRED`] line, a
    /// real-tier fixture-oracle clause its [`FIXTURE_ONLY`] line, a
    /// fixture-tier one its [`FIXTURE_ORACLE`] line, and any other clause that
    /// runs nothing. Mutant: a spelling moved, or a clause that runs printing.
    #[test]
    fn each_decision_prints_its_line() {
        let say = |tier: Tier, tag| {
            let d = tier
                .decide("g: ik head", Some(tag))
                .expect("a tagged clause");
            d.line("g: ik head", Some(tag))
        };
        assert_eq!(
            say(Tier::Real, Tag::FixtureOracle).as_deref(),
            Some("fixture-only(oracle): g: ik head")
        );
        assert_eq!(
            say(Tier::Fixture, Tag::FixtureOracle).as_deref(),
            Some("fixture-oracle: g: ik head")
        );
        assert_eq!(
            say(Tier::Fixture, Tag::Oracle).as_deref(),
            Some("deferred(real) oracle: g: ik head")
        );
        assert_eq!(say(Tier::Real, Tag::Oracle), None);
        assert_eq!(say(Tier::Fixture, Tag::SelfConsistency), None);
        assert_eq!(say(Tier::Real, Tag::SelfConsistency), None);
        assert!(fixture_only_line("x").starts_with(FIXTURE_ONLY));
        assert!(fixture_oracle_line("x").starts_with(FIXTURE_ORACLE));
    }

    /// A clause's call prints its decision's line to the gate's output, counts it in the tally's
    /// kind and answers whether it runs: a fixture-oracle clause in the real tier prints
    /// `fixture-only(oracle)`, is counted as left to the fixture tier and does not run; in the
    /// fixture tier it prints `fixture-oracle`, runs and is counted as run; an oracle clause
    /// in the fixture tier is deferred; a self-consistency clause prints nothing in either.
    /// Mutant: the line not written, the decision not counted, or counted in another kind.
    #[test]
    fn a_clause_call_prints_counts_and_answers() {
        let call = |tier: Tier, tag: Tag| {
            let (tally, mut out) = (Tally::new(), Vec::new());
            let runs =
                run_clause_in(tier, "g: ik head", tag, &tally, &mut out).expect("a tagged clause");
            (runs, String::from_utf8(out).expect("UTF-8"), tally.counts())
        };
        assert_eq!(
            call(Tier::Real, Tag::FixtureOracle),
            (
                false,
                "fixture-only(oracle): g: ik head\n".to_string(),
                (0, 0, 1)
            )
        );
        assert_eq!(
            call(Tier::Fixture, Tag::FixtureOracle),
            (true, "fixture-oracle: g: ik head\n".to_string(), (1, 0, 0))
        );
        assert_eq!(
            call(Tier::Fixture, Tag::Oracle),
            (
                false,
                "deferred(real) oracle: g: ik head\n".to_string(),
                (0, 1, 0)
            )
        );
        assert_eq!(
            call(Tier::Real, Tag::Oracle),
            (true, String::new(), (1, 0, 0))
        );
        assert_eq!(
            call(Tier::Fixture, Tag::SelfConsistency),
            (true, String::new(), (1, 0, 0))
        );
    }

    /// The card experts' clause runs as a self-consistency clause everywhere but on a fixture variant
    /// the card reads no routed layer of, where the fixture tier leaves it by its own tag; the real
    /// tier runs it whatever the flag says. Mutant: the flag ignored, or the tag borrowed from
    /// another kind (the line names it).
    #[test]
    fn the_card_clause_is_left_only_on_a_variant_with_no_card_layer() {
        let call = |tier: Tier, no_card_layer: bool| {
            let (tally, mut out) = (Tally::new(), Vec::new());
            let runs = card_clause_in(tier, no_card_layer, "(card) slots", &tally, &mut out)
                .expect("a card clause");
            (runs, String::from_utf8(out).expect("UTF-8"), tally.counts())
        };
        assert_eq!(call(Tier::Fixture, false), (true, String::new(), (1, 0, 0)));
        assert_eq!(
            call(Tier::Fixture, true),
            (
                false,
                "deferred(real) no-card-layer: (card) slots\n".to_string(),
                (0, 1, 0)
            )
        );
        assert_eq!(call(Tier::Real, true), (true, String::new(), (1, 0, 0)));
    }

    /// The layout clause runs as a self-consistency clause whenever the file holds a layer of its
    /// layout; a fixture file with none leaves it by its own tag, and the real tier runs it
    /// whatever the flag says. Mutant: `holds` taken in place of `!holds` (the clause that has its
    /// layer left, the one without it run), the tag borrowed from another kind (the line names
    /// it), or the real tier deferring.
    #[test]
    fn the_layout_clause_is_left_only_on_a_fixture_with_no_layer_of_its_layout() {
        let call = |tier: Tier, holds: bool| {
            let (tally, mut out) = (Tally::new(), Vec::new());
            let runs = layout_clause_in(tier, holds, "(j) unjoined plan", &tally, &mut out)
                .expect("a layout clause");
            (runs, String::from_utf8(out).expect("UTF-8"), tally.counts())
        };
        assert_eq!(call(Tier::Fixture, true), (true, String::new(), (1, 0, 0)));
        assert_eq!(
            call(Tier::Fixture, false),
            (
                false,
                "deferred(real) no-layout-layer: (j) unjoined plan\n".to_string(),
                (0, 1, 0)
            )
        );
        assert_eq!(call(Tier::Real, false), (true, String::new(), (1, 0, 0)));
        assert_eq!(call(Tier::Real, true), (true, String::new(), (1, 0, 0)));
    }

    /// The room clause runs as a self-consistency clause whenever the card has the room, in either
    /// tier; a card without it leaves the clause in both tiers by its own tag, the line the batch
    /// counts, and counts it with the deferrals. Mutant: `room_enough` taken in place of
    /// `!room_enough`, the real tier running the clause, the tag borrowed from another kind (the
    /// line names it), or the deferral not counted.
    #[test]
    fn the_room_clause_is_left_only_on_a_card_without_the_room() {
        let call = |tier: Tier, room_enough: bool| {
            let (tally, mut out) = (Tally::new(), Vec::new());
            let runs = room_clause_in(tier, room_enough, "(n2) against (n1)", &tally, &mut out)
                .expect("a room clause");
            (runs, String::from_utf8(out).expect("UTF-8"), tally.counts())
        };
        for tier in [Tier::Real, Tier::Fixture] {
            assert_eq!(call(tier, true), (true, String::new(), (1, 0, 0)));
            assert_eq!(
                call(tier, false),
                (
                    false,
                    "deferred(real) no-card-room: (n2) against (n1)\n".to_string(),
                    (0, 1, 0)
                )
            );
        }
    }

    /// The sidecar clause runs as a self-consistency clause whenever the plan carries the sidecar,
    /// in either tier; a plan with an arena leaves the clause in both tiers by its own tag, the line
    /// the batch counts, and counts it with the deferrals. Mutant: `carried` taken in place of
    /// `!carried`, the real tier running the clause, the tag borrowed from another kind (the line
    /// names it), or the deferral not counted.
    #[test]
    fn the_sidecar_clause_is_left_only_on_a_plan_with_an_arena() {
        let call = |tier: Tier, carried: bool| {
            let (tally, mut out) = (Tally::new(), Vec::new());
            let runs = sidecar_clause_in(tier, carried, "(vii) r8 off", &tally, &mut out)
                .expect("a sidecar clause");
            (runs, String::from_utf8(out).expect("UTF-8"), tally.counts())
        };
        for tier in [Tier::Real, Tier::Fixture] {
            assert_eq!(call(tier, true), (true, String::new(), (1, 0, 0)));
            assert_eq!(
                call(tier, false),
                (
                    false,
                    "deferred(real) no-sidecar-plan: (vii) r8 off\n".to_string(),
                    (0, 1, 0)
                )
            );
        }
    }

    /// The native FP4 clause runs as a self-consistency clause whenever the build has the product,
    /// in either tier; a build without it leaves the clause in both tiers by its own tag, the line
    /// the batch counts, and counts it with the deferrals. Mutant: `built` taken in place of
    /// `!built`, the real tier running the clause, the tag borrowed from another kind (the line
    /// names it), or the deferral not counted.
    #[test]
    fn the_native_fp4_clause_is_left_only_on_a_build_without_the_product() {
        let call = |tier: Tier, built: bool| {
            let (tally, mut out) = (Tally::new(), Vec::new());
            let runs = native_fp4_clause_in(tier, built, "(n) native pass", &tally, &mut out)
                .expect("a native FP4 clause");
            (runs, String::from_utf8(out).expect("UTF-8"), tally.counts())
        };
        for tier in [Tier::Real, Tier::Fixture] {
            assert_eq!(call(tier, true), (true, String::new(), (1, 0, 0)));
            assert_eq!(
                call(tier, false),
                (
                    false,
                    "deferred(real) no-native-fp4: (n) native pass\n".to_string(),
                    (0, 1, 0)
                )
            );
        }
    }

    /// A plan (b′) arm needs two cards in view: one card or none lacks it and the line says how
    /// many are in view, two or more do not. Mutant: `<` taken as `<=`, or the count not named.
    #[test]
    fn a_plan_bp_arm_lacks_a_second_card_below_two_in_view() {
        for in_view in [0, 1] {
            let why = two_cards_lack_in(in_view).expect("fewer than two cards");
            assert!(why.ends_with(&format!("{in_view} in view")), "{why}");
        }
        for in_view in [2, 3, 8] {
            assert_eq!(two_cards_lack_in(in_view), None, "{in_view} cards");
        }
    }

    /// The reference's union lacks room exactly when its bytes pass the stage card's usable bytes,
    /// and the line names both and the card. Mutant: `>` taken as `>=`, or the card's name left out.
    #[test]
    fn the_union_lacks_room_only_past_the_stage_cards_usable_bytes() {
        assert_eq!(union_lack(100, 100, "A"), None);
        assert_eq!(union_lack(0, 100, "A"), None);
        let why = union_lack(101, 100, "RTX_5090").expect("past the card");
        for part in ["101 B", "RTX_5090", "100 usable bytes"] {
            assert!(why.contains(part), "{part}: {why}");
        }
    }

    /// An arm the view cannot run is left clause by clause in either tier: the why line first,
    /// then one `no-card-room` line a clause, every clause counted as left to the real tier and none
    /// as run. Mutant: a clause left out, the clause run, or the deferral not counted.
    #[test]
    fn an_arm_without_room_leaves_every_clause_by_name() {
        for tier in [Tier::Real, Tier::Fixture] {
            let (tally, mut out) = (Tally::new(), Vec::new());
            defer_for_room_in(tier, &["(a) one", "(b) two"], "two cards", &tally, &mut out)
                .expect("a deferral");
            assert_eq!(
                String::from_utf8(out).expect("UTF-8"),
                "no-card-room: two cards\n\
                 deferred(real) no-card-room: (a) one\n\
                 deferred(real) no-card-room: (b) two\n",
                "{tier:?}"
            );
            assert_eq!(tally.counts(), (0, 2, 0), "{tier:?}");
        }
    }

    /// The NVMe tier's clause runs as a self-consistency clause whenever the file keeps enough
    /// routed layers on the host; a fixture without them leaves it by its own tag, the real tier
    /// runs it whatever the premise says, and a selected variant without them is a named error.
    /// Mutant: the premise ignored, the tag borrowed from another kind (the line names it), or the
    /// variant allowed to defer.
    #[test]
    fn the_host_clause_is_left_only_on_a_fixture_with_too_few_host_layers() {
        let call = |tier: Tier, host_enough: bool, variant: bool| {
            let (tally, mut out) = (Tally::new(), Vec::new());
            let runs = host_clause_in(tier, host_enough, variant, "tier: attach", &tally, &mut out);
            (
                runs.map_err(|e| e.to_string()),
                String::from_utf8(out).expect("UTF-8"),
                tally.counts(),
            )
        };
        assert_eq!(
            call(Tier::Fixture, true, false),
            (Ok(true), String::new(), (1, 0, 0))
        );
        assert_eq!(
            call(Tier::Fixture, true, true),
            (Ok(true), String::new(), (1, 0, 0))
        );
        assert_eq!(
            call(Tier::Fixture, false, false),
            (
                Ok(false),
                "deferred(real) no-host-layer: tier: attach\n".to_string(),
                (0, 1, 0)
            )
        );
        assert_eq!(
            call(Tier::Real, false, false),
            (Ok(true), String::new(), (1, 0, 0))
        );
        assert_eq!(
            call(Tier::Real, false, true),
            (Ok(true), String::new(), (1, 0, 0))
        );
        let (named, printed, counted) = call(Tier::Fixture, false, true);
        let err = named.expect_err("a variant that defers");
        assert!(err.contains("fixture variant keeps too few"), "{err}");
        assert_eq!((printed, counted), (String::new(), (0, 0, 0)));
    }

    /// The tally counts each kind of decision once, and its line has the
    /// third term only when a clause was left to the fixture tier, so every
    /// line a gate printed before a fixture-oracle clause existed is the same
    /// bytes. Mutant: the third term printed at 0, or a decision counted in
    /// another kind.
    #[test]
    fn the_tally_counts_and_prints_three_kinds() {
        let t = Tally::new();
        for d in [
            Decision::Run,
            Decision::Run,
            Decision::Run,
            Decision::Deferred(Tag::Oracle),
            Decision::Deferred(Tag::Scale),
        ] {
            t.record(d);
        }
        assert_eq!(t.counts(), (3, 2, 0));
        t.record(Decision::FixtureOnly);
        t.record(Decision::FixtureOnly);
        assert_eq!(t.counts(), (3, 2, 2));
        assert_eq!(
            tally_text(3, 2, 0),
            "clauses: 3 ran, 2 left to the real tier"
        );
        assert_eq!(
            tally_text(0, 0, 0),
            "clauses: 0 ran, 0 left to the real tier"
        );
        assert_eq!(
            tally_text(3, 2, 2),
            "clauses: 3 ran, 2 left to the real tier, 2 left to the fixture tier"
        );
    }

    /// A tally of the clauses `tier` decides, one per tag, each through a gate's call.
    fn tally_of(tier: Tier, tags: &[Tag]) -> Tally {
        let (tally, mut out) = (Tally::new(), Vec::new());
        for (i, &tag) in tags.iter().enumerate() {
            run_clause_in(tier, &format!("g: clause {i}"), tag, &tally, &mut out)
                .expect("a tagged clause");
        }
        tally
    }

    /// The error text of the check, for a count that differs.
    fn mismatch(tier: Tier, declared: usize, tally: &Tally) -> String {
        expect_fixture_oracle_in(tier, "gate_x", declared, tally)
            .expect_err("a count that differs from the declared one")
            .to_string()
    }

    /// The fixture tier counts the fixture-oracle clauses that ran, and not the other clauses that
    /// ran (3 fixture-oracle and 2 self-consistency runs make `ran` 5 and the fixture-oracle term
    /// 3; the one oracle deferral is `left_to_real` 1). The declared count equal is `Ok`; one more
    /// is a clause that did not run, one fewer a clause the gate does not declare, each naming the
    /// gate, both counts and the tier. The same tally read as the real tier's holds no clause left
    /// to the fixture tier.
    /// Mutant: every `Run` counted in the fixture-oracle term (`Ok` at 3 reads 5), the tier's
    /// terms swapped, or the two causes swapped.
    #[test]
    fn the_fixture_tier_holds_its_fixture_oracle_runs_to_the_declared_count() {
        let tally = tally_of(
            Tier::Fixture,
            &[
                Tag::FixtureOracle,
                Tag::FixtureOracle,
                Tag::FixtureOracle,
                Tag::SelfConsistency,
                Tag::SelfConsistency,
                Tag::Oracle,
            ],
        );
        assert_eq!(
            expect_fixture_oracle_in(Tier::Fixture, "gate_x", 3, &tally).map_err(|e| e.to_string()),
            Ok(())
        );
        assert_eq!(tally.counts(), (5, 1, 0));
        assert_eq!(tally.fixture_oracle_ran(), 3);
        assert_eq!(
            mismatch(Tier::Fixture, 4, &tally),
            "gate_x: 3 fixture-oracle clauses ran in the fixture tier, the gate declares 4 \
             — a clause did not run"
        );
        assert_eq!(
            mismatch(Tier::Fixture, 2, &tally),
            "gate_x: 3 fixture-oracle clauses ran in the fixture tier, the gate declares 2 \
             — a clause is not declared"
        );
        assert!(expect_fixture_oracle_in(Tier::Real, "gate_x", 0, &tally).is_ok());
        assert_eq!(
            mismatch(Tier::Real, 3, &tally),
            "gate_x: 0 fixture-oracle clauses left to the fixture tier, the gate declares 3 \
             — a clause did not run"
        );
    }

    /// The real tier counts the clauses left to the fixture tier: 2 fixture-oracle clauses are
    /// decided `FixtureOnly`, and the oracle and self-consistency clauses that run beside them
    /// are not counted (`ran` 2, the fixture-oracle term 0). Declared 2 is `Ok`; 3 is a clause that
    /// did not run, 1 a clause the gate does not declare. The same tally read as the fixture
    /// tier's holds no fixture-oracle run, and a gate that declares none passes on a tally with none.
    /// Mutant: the real tier reading the fixture-oracle term, or `FixtureOnly` not counted.
    #[test]
    fn the_real_tier_holds_its_fixture_only_clauses_to_the_declared_count() {
        let tally = tally_of(
            Tier::Real,
            &[
                Tag::FixtureOracle,
                Tag::FixtureOracle,
                Tag::Oracle,
                Tag::SelfConsistency,
            ],
        );
        assert_eq!(tally.counts(), (2, 0, 2));
        assert_eq!(tally.fixture_oracle_ran(), 0);
        assert_eq!(
            expect_fixture_oracle_in(Tier::Real, "gate_x", 2, &tally).map_err(|e| e.to_string()),
            Ok(())
        );
        assert_eq!(
            mismatch(Tier::Real, 3, &tally),
            "gate_x: 2 fixture-oracle clauses left to the fixture tier, the gate declares 3 \
             — a clause did not run"
        );
        assert_eq!(
            mismatch(Tier::Real, 1, &tally),
            "gate_x: 2 fixture-oracle clauses left to the fixture tier, the gate declares 1 \
             — a clause is not declared"
        );
        assert_eq!(
            mismatch(Tier::Fixture, 2, &tally),
            "gate_x: 0 fixture-oracle clauses ran in the fixture tier, the gate declares 2 \
             — a clause did not run"
        );
        for tier in [Tier::Real, Tier::Fixture] {
            assert!(expect_fixture_oracle_in(tier, "gate_x", 0, &Tally::new()).is_ok());
        }
    }

    /// A clause with no tag in the fixture tier is an error that names the
    /// clause and every tag, not a run and not a deferral.
    /// Mutant: the `(Tier::Fixture, None)` arm returns `Ok(Decision::Run)`.
    #[test]
    fn an_untagged_clause_in_the_fixture_tier_is_a_named_error() {
        let e = Tier::Fixture
            .decide("e: free run", None)
            .expect_err("an untagged clause ran in the fixture tier");
        assert_eq!(e, TierError::Untagged("e: free run".to_string()));
        let text = e.to_string();
        assert!(text.contains("\"e: free run\""), "{text}");
        for tag in Tag::ALL {
            assert!(text.contains(tag.name()), "{text}");
        }
        assert!(Tier::Fixture.clause("e: free run", None).is_err());
    }

    /// The deferred line starts with the deferred prefix followed by the tag and clause.
    #[test]
    fn the_deferred_line_is_what_the_batch_counts() {
        assert_eq!(
            deferred_line("h: ik argmax", Tag::Oracle),
            "deferred(real) oracle: h: ik argmax"
        );
        assert!(deferred_line("x", Tag::Scale).starts_with(&format!("{DEFERRED} ")));
    }

    /// The fixture tier wants the generator's version key and refuses a
    /// subset file; the real tier reads nothing.
    /// Mutant: the version test dropped, or the subset test dropped.
    #[test]
    fn the_fixture_tier_opens_only_a_whole_fixture() {
        let p = Path::new("/m/f-00001-of-00001.gguf");
        let whole = ["general.name", VERSION_KEY, "bloomery.fixture.seed"];
        assert_eq!(Tier::Fixture.check_file(p, whole), Ok(()));
        assert_eq!(
            Tier::Fixture.check_file(p, ["general.name", "x.block_count"]),
            Err(TierError::NotFixture(p.display().to_string()))
        );
        let subset = [VERSION_KEY, SUBSET_KEY];
        assert_eq!(
            Tier::Fixture.check_file(p, subset),
            Err(TierError::SubsetFile(p.display().to_string()))
        );
        assert_eq!(
            Tier::Fixture.check_file(p, []),
            Err(TierError::NotFixture(p.display().to_string()))
        );
        assert_eq!(Tier::Real.check_file(p, []), Ok(()));
        assert_eq!(Tier::Real.check_file(p, subset), Ok(()));
        let e = Tier::Fixture.check_file(p, []).expect_err("not a fixture");
        assert!(e.to_string().contains("never opens a real one"), "{e}");
    }

    /// The generator names the two header keys this module reads: some file
    /// of the model crate holds each as a string literal, so a rename there
    /// is red here.
    #[test]
    fn the_generator_writes_the_keys_this_module_reads() {
        fn sources(dir: &Path, out: &mut String) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    sources(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
                }
            }
        }
        let mut text = String::new();
        sources(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../model/src"),
            &mut text,
        );
        assert!(
            !text.is_empty(),
            "crates/model/src is not where this test reads it"
        );
        for key in [VERSION_KEY, SUBSET_KEY] {
            assert!(
                text.contains(&format!("\"{key}\"")),
                "the generator in crates/model/src has no {key:?} literal"
            );
        }
    }

    /// A gate acts on the card budget in the fixture tier whatever its real list holds, once; the
    /// real tier acts on its own list alone. Mutant: the fixture arm dropped or pushing twice.
    #[test]
    fn the_fixture_tier_acts_on_the_card_budget() {
        assert_eq!(acts_in(Tier::Real, &["A"]), ["A"]);
        assert_eq!(acts_in(Tier::Fixture, &["A"]), ["A", CARD_BUDGET]);
        assert_eq!(
            acts_in(Tier::Fixture, &["A", CARD_BUDGET]),
            ["A", CARD_BUDGET]
        );
    }

    /// The real tier plans under the caller's lever whatever the header holds; the fixture tier
    /// under the header's budget plus its card's set-aside and a drafting load's card bytes, and
    /// refuses a lever that names another budget than the recorded one and a header with none.
    /// Mutant: the set-aside or the extra dropped or doubled, the lever held to the sum, the
    /// lever preferred, the real tier reading the header.
    #[test]
    fn the_budget_is_the_levers_in_the_real_tier_and_the_headers_plus_the_draft_in_the_fixture() {
        let b = |t, h: Option<(u64, u64)>, l: Option<u64>, x| {
            let h = h.map(|(recorded, card_set_aside)| HeaderBudget {
                recorded,
                card_set_aside,
            });
            budget_levers(t, h, l.into(), x).map(|p| p.card_budget_bytes.every())
        };
        assert_eq!(b(Tier::Real, Some((9, 3)), None, 5).expect("real"), None);
        assert_eq!(b(Tier::Real, None, Some(7), 5).expect("real"), Some(7));
        assert_eq!(
            b(Tier::Fixture, Some((9, 0)), None, 0).expect("plain"),
            Some(9)
        );
        assert_eq!(
            b(Tier::Fixture, Some((9, 0)), Some(9), 5).expect("draft"),
            Some(14)
        );
        assert_eq!(
            b(Tier::Fixture, Some((9, 3)), Some(9), 5).expect("a card that sets aside more"),
            Some(17)
        );
        assert!(b(Tier::Fixture, Some((9, 3)), Some(12), 0).is_err());
        assert!(b(Tier::Fixture, Some((9, 0)), Some(8), 0).is_err());
        assert!(b(Tier::Fixture, None, None, 0).is_err());
        assert!(b(Tier::Fixture, Some((u64::MAX, 0)), None, 1).is_err());
        assert!(b(Tier::Fixture, Some((u64::MAX, 1)), None, 0).is_err());
        let nine = Some(HeaderBudget {
            recorded: 9,
            card_set_aside: 0,
        });
        let per = CardBudget::Per(vec![(0, 9)]);
        let real = budget_levers(Tier::Real, nine, per.clone(), 0).expect("real");
        assert_eq!(real.card_budget_bytes, per);
        let e = budget_levers(Tier::Fixture, nine, per, 0).expect_err("a list");
        assert!(e.to_string().contains("header's one budget"), "{e}");
    }

    #[test]
    fn a_recorded_budget_is_checked_before_a_gate_can_use_it() {
        use gguf::Value;

        let dir = temp("budget");
        let path = dir.join("no-hparams-qwen38.gguf");
        let mut keys = vec![
            (
                gguf::GENERAL_ARCHITECTURE.into(),
                Value::String("qwen4exp".into()),
            ),
            (KEY_CARD_BUDGET.into(), Value::U64(9_490_661_376)),
        ];
        write_fixture(&path, 1, &keys);
        let split = Split::open(&path).unwrap();
        let error = header_budget(&split)
            .expect_err("the planner must check the header")
            .to_string();
        assert!(error.contains("no-hparams-qwen38.gguf"), "{error}");
        assert!(error.contains("metadata"), "{error}");
        assert!(!error.contains("stale"), "{error}");
        assert!(!error.contains("regenerate"), "{error}");
        drop(split);

        keys[0].1 = Value::String("nemotron_h".into());
        write_fixture(&path, 1, &keys);
        assert_eq!(
            header_budget(&Split::open(&path).unwrap()).unwrap(),
            Some(HeaderBudget {
                recorded: 9_490_661_376,
                card_set_aside: 0
            })
        );
        keys[1].1 = Value::U64(0);
        write_fixture(&path, 1, &keys);
        assert!(header_budget(&Split::open(&path).unwrap()).is_err());
        keys[1].1 = Value::String("bad".into());
        write_fixture(&path, 1, &keys);
        assert!(header_budget(&Split::open(&path).unwrap()).is_err());
        write_fixture(&path, 1, &[]);
        assert_eq!(header_budget(&Split::open(&path).unwrap()).unwrap(), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A stale budget's error through `planned`, the re-plan `header_budget` makes: the file,
    /// the recorded budget, the counts and the regeneration step. Mutant: the mismatch mapped to
    /// the generic path-and-error text, or the card set-aside read off a family that names none.
    #[test]
    fn a_budget_mismatch_names_the_file_and_the_fix_by_kind() {
        use model::fixture::{Budget, CardExperts};

        let dir = temp("stale-budget");
        let path = dir.join("stale.gguf");
        write_fixture(&path, 1, &[]);
        let split = Split::open(&path).unwrap();
        let planner = Budget {
            ctx: 1,
            card_experts: |_, cap| {
                Ok(CardExperts {
                    per_layer: vec![cap.unwrap_or(8)],
                    experts: 8,
                })
            },
            card_set_aside: None,
        };
        // A trunk's stale budget names the regeneration step.
        assert_eq!(
            planned(&planner, &split, &path, 4, None, "glm5next").unwrap(),
            0
        );
        let error = planned(&planner, &split, &path, 3, None, "glm5next")
            .unwrap_err()
            .to_string();
        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(error.contains("stale recorded fixture budget 3"), "{error}");
        // PIN(2026-10-24): a recorded budget is the least cap holding at least half, so the check
        // names the half it fell short of ("not at least 4"), not an exact count ("not [4]").
        assert!(error.contains("not at least 4"), "{error}");
        assert!(error.contains("regenerate the fixture"), "{error}");
        assert!(
            error
                .contains("docs/contrib/local-check.md, 'When a recorded fixture budget is stale'"),
            "{error}"
        );
        // A variant's names the variant and the requant that fixes it, not a regeneration.
        let mismatch = model::fixture::check_budget(&planner, &split, 3).unwrap_err();
        let error = fixture_budget_error(&path, 3, mismatch, Some("q2kxl"), "glm5next");
        assert!(error.contains("variant q2kxl"), "{error}");
        assert!(error.contains("stale budget 3"), "{error}");
        // PIN(2026-10-24): as above, the half a plan fell short of.
        assert!(error.contains("not at least 4"), "{error}");
        assert!(
            error.contains("just fixture-requant glm5next q2kxl"),
            "{error}"
        );
        assert!(!error.contains("regenerate"), "{error}");
        // The recipe's word is the family's model profile, its fixture's architecture — not the
        // family's directory: the qwen38 fixture family's is qwen4exp.
        let mismatch = model::fixture::check_budget(&planner, &split, 3).unwrap_err();
        let error = fixture_budget_error(&path, 3, mismatch, Some("q38dense"), "qwen4exp");
        assert!(
            error.contains("just fixture-requant qwen4exp q38dense"),
            "{error}"
        );
        drop(split);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A host-only variant's recorded budget holds through `planned`: the plan of a file whose
    /// experts all stay off the card has no half to fall short of, so any cap that plans it holds.
    /// A base fixture of that plan is refused by name.
    /// Mutant: `planned` checking a variant by the base fixture's rule, which refuses the
    /// host-only variant.
    #[test]
    fn a_host_only_variants_budget_holds_and_a_base_fixtures_does_not() {
        use model::fixture::{Budget, CardExperts, FixtureError};

        const MIB: u64 = 1024 * 1024;
        let dir = temp("host-only-budget");
        let path = dir.join("host-only.gguf");
        write_fixture(&path, 1, &[]);
        let split = Split::open(&path).unwrap();
        let planner = Budget {
            ctx: 1,
            card_experts: |_, cap| match cap {
                Some(c) if c < 3 * MIB => {
                    Err(FixtureError::Budget("no room for dense weights".into()))
                }
                _ => Ok(CardExperts {
                    per_layer: vec![0, 0, 0],
                    experts: 8,
                }),
            },
            card_set_aside: None,
        };
        assert_eq!(
            planned(
                &planner,
                &split,
                &path,
                3 * MIB,
                Some("hostonly"),
                "deepseek41"
            )
            .unwrap(),
            0
        );
        let error = planned(&planner, &split, &path, 3 * MIB, None, "deepseek41")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("no layer of the file holds a card expert"),
            "{error}"
        );
        // A larger cap holds too: no cap puts an expert on a card. One the dense tensors do not
        // fit is the planner's refusal, naming the variant.
        assert!(
            planned(
                &planner,
                &split,
                &path,
                9 * MIB,
                Some("hostonly"),
                "deepseek41"
            )
            .is_ok()
        );
        let error = planned(
            &planner,
            &split,
            &path,
            2 * MIB,
            Some("hostonly"),
            "deepseek41",
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("variant hostonly:"), "{error}");
        assert!(error.contains("no room for dense weights"), "{error}");
        drop(split);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A variant's budget is replanned on its own file before a gate can use it: every planned
    /// family's variant is held to its planner, so the base budget a bare header records is
    /// refused naming the variant; a fixed family's variant keeps the trunk's value unchecked, and
    /// one of a family without a fixture spec is refused by its architecture.
    /// Mutant: the check skipped on a variant again, which returns every row's base budget.
    #[test]
    fn a_variants_budget_is_replanned_on_its_own_file() {
        use gguf::Value;

        let dir = temp("variant-budget");
        let path = dir.join("variant.gguf");
        let base = 9_490_661_376u64;
        let rows = model::fixture::variant_parse_table(include_str!(
            "../../../tools/fixture-variants.tsv"
        ))
        .unwrap();
        assert!(!rows.is_empty(), "the shipped table names no variant");
        let mut planned = 0;
        for row in &rows {
            let arch = model::fixture::variant_source_arch(&row.family);
            let keys = [
                (
                    gguf::GENERAL_ARCHITECTURE.into(),
                    Value::String(arch.to_string()),
                ),
                (KEY_CARD_BUDGET.into(), Value::U64(base)),
                (
                    model::fixture::KEY_VARIANT.into(),
                    Value::String(row.tag.clone()),
                ),
            ];
            write_fixture(&path, 1, &keys);
            let read = header_budget(&Split::open(&path).unwrap());
            let Some(spec) = model::arch::registry::fixture_spec(arch) else {
                assert_eq!(
                    arch, "muse-glimmer",
                    "variant {}: only a family whose gate names its file has no spec",
                    row.tag
                );
                let error = read
                    .expect_err("a family without a spec has no budget to replan")
                    .to_string();
                assert!(error.contains("no fixture spec"), "{error}");
                continue;
            };
            if let model::fixture::CardBudget::Fixed(_) = spec.card_budget {
                assert_eq!(
                    read.unwrap(),
                    Some(HeaderBudget {
                        recorded: base,
                        card_set_aside: 0
                    }),
                    "variant {}: a fixed family keeps the trunk's value",
                    row.tag
                );
                continue;
            }
            planned += 1;
            let error = read
                .expect_err("a planned family's variant is held to its own plan")
                .to_string();
            assert!(error.contains(&row.tag), "{error}");
            assert!(error.contains(&path.display().to_string()), "{error}");
        }
        assert!(
            planned > 0,
            "the shipped table names no planned family's variant"
        );
        // A fixed family records one value for trunk and variant alike: nothing is replanned.
        let keys = [
            (
                gguf::GENERAL_ARCHITECTURE.into(),
                Value::String("nemotron_h".into()),
            ),
            (KEY_CARD_BUDGET.into(), Value::U64(base)),
            (
                model::fixture::KEY_VARIANT.into(),
                Value::String("sometag".into()),
            ),
        ];
        write_fixture(&path, 1, &keys);
        assert_eq!(
            header_budget(&Split::open(&path).unwrap()).unwrap(),
            Some(HeaderBudget {
                recorded: base,
                card_set_aside: 0
            })
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn every_gate_header_budget_reader_uses_the_checked_owner() {
        for (caller, source, call) in [
            (
                "plan_levers",
                include_str!("tier.rs")
                    .split("#[cfg(test)]")
                    .next()
                    .unwrap(),
                "header_budget(split)?",
            ),
            (
                "qwen4exp MTP init",
                include_str!("bin/gate_qwen4exp_mtp.rs"),
                "tier::header_budget(&file)?",
            ),
            (
                "GLM init_file",
                include_str!("bin/shared/glm5next_tier.rs"),
                "tier::header_budget(&split)?",
            ),
            (
                "DeepSeek two-card run",
                include_str!("bin/gate_deepseek41_twocard.rs"),
                "bloomery_gpu_gates::tier::header_budget(&head)?",
            ),
            (
                "budget admission fixture lookup",
                include_str!("tier.rs")
                    .split("#[cfg(test)]")
                    .next()
                    .unwrap(),
                ".and_then(model::arch::registry::fixture_spec)",
            ),
            (
                "fixture CLI lookup",
                include_str!("../../model-hf/src/bin/fixture.rs"),
                "arch.and_then(registry::fixture_spec)",
            ),
        ] {
            assert!(source.contains(call), "{caller} does not call its owner");
        }
    }

    /// A temp directory of this process for one test, empty.
    fn temp(what: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bloomery-gates-tier-{what}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        dir
    }

    /// A GGUF file at `path` whose header holds the fixture generator's version key and `seed`
    /// and `extra` metadata (`gguf::write`'s `Writer`, no tensor).
    fn write_fixture(path: &Path, seed: u64, extra: &[(String, gguf::Value)]) {
        use gguf::Value;
        use gguf::write::{Layout, Writer};
        let mut kvs = vec![
            (VERSION_KEY.to_string(), Value::U32(1)),
            ("bloomery.fixture.seed".to_string(), Value::U64(seed)),
        ];
        kvs.extend_from_slice(extra);
        let layout =
            Layout::new(&kvs, Vec::new()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let file =
            std::fs::File::create(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Writer::new(file, layout)
            .and_then(Writer::finish)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }

    /// A node-dump set at `dir` whose manifest states `model` and `fixture` (the text after the
    /// tab of its `# fixture` line) and `build`, with one tensor row and, when `complete`, the
    /// trailer.
    fn write_set(dir: &Path, model: &str, fixture: &str, build: &str, complete: bool) {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let mut lines = vec![
            format!("# model\t{model}"),
            format!("# fixture\t{fixture}"),
            format!("# build\t{build}"),
            "# arch\ttesta".to_string(),
            "# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top".to_string(),
            "tensor\tl_out-0\t0\tf32\t1\t1\t1\t1\t4\t0\tADD".to_string(),
        ];
        if complete {
            lines.push("# complete\t1\t0".to_string());
        }
        let path = dir.join("MANIFEST.tsv");
        std::fs::write(&path, format!("{}\n", lines.join("\n")))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }

    /// The fixture file `FIXTURE_FILE` names, as a family's `runs` reads it: a static, since a
    /// `Family` holds a `fn`, and no environment variable is set.
    static FIXTURE_FILE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

    fn runs_the_temp_fixture() -> Result<String, RefError> {
        FIXTURE_FILE
            .get()
            .cloned()
            .ok_or_else(|| RefError::Missing {
                path: PathBuf::new(),
                what: "the test's fixture file is not written".to_string(),
            })
    }

    fn runs_no_fixture() -> Result<String, RefError> {
        Err(RefError::Missing {
            path: PathBuf::from("/fixtures/testa"),
            what: "fixture: /fixtures/testa holds 0 first shards".to_string(),
        })
    }

    const RECIPE: &str = "BLOOMERY_TIER=fixture just dump-test [VARIANT]";

    static TEST_FAMILY: Family = Family {
        name: "fx-test",
        sets: &["fx_set", "fx_other"],
        resolve: None,
        recipe: RECIPE,
        identity: Identity::FixtureManifest,
        arch: Some("testa"),
        build: Some(refset::family::Build::Is("abc12345")),
        runs: Some(runs_the_temp_fixture),
        draft_runs: None,
        consumers: &[],
    };

    /// [`TEST_FAMILY`] with a real family's identity, whose check cannot tell a generation of the
    /// fixture.
    static REAL_FAMILY: Family = Family {
        name: "ik-test",
        sets: &["fx_set"],
        resolve: None,
        recipe: RECIPE,
        identity: Identity::Manifest,
        arch: Some("testa"),
        build: Some(refset::family::Build::Is("abc12345")),
        runs: Some(runs_the_temp_fixture),
        draft_runs: None,
        consumers: &[],
    };

    /// [`TEST_FAMILY`] whose fixture file is not there.
    static NO_FIXTURE_FAMILY: Family = Family {
        name: "fx-test",
        sets: &["fx_set", "fx_other"],
        resolve: None,
        recipe: RECIPE,
        identity: Identity::FixtureManifest,
        arch: Some("testa"),
        build: Some(refset::family::Build::Is("abc12345")),
        runs: Some(runs_no_fixture),
        draft_runs: None,
        consumers: &[],
    };

    /// A fixture-oracle clause's set, opened through the fixture family's check: a set dumped on
    /// the fixture the tree runs opens and returns its path; a set that is not there is `Missing`
    /// naming the path and the family's own recipe; one dumped on another generation of the
    /// fixture (`# fixture` differs) is `Stale`, one by another ik build `Foreign`, one with no
    /// trailer `Unfinished`, one with a row that does not parse `Malformed`, each naming the
    /// clause and its kind; and none of them opens as a deferral.
    /// Mutant: `Missing` read as `Ok`, the stale check dropped, a kind's label moved.
    #[test]
    fn a_fixture_set_opens_or_fails_by_name() {
        let root = temp("set");
        let first = root.join("f-00001-of-00001.gguf");
        write_fixture(&first, 1, &[]);
        let first_text = first.display().to_string();
        FIXTURE_FILE
            .set(first_text.clone())
            .expect("this test alone sets the fixture file");
        let ours = refset::fixture::line(&first).expect("the fixture file's line");
        let ours = ours
            .strip_prefix(refset::fixture::LINE_PREFIX)
            .expect("a fixture line");
        let theirs = {
            let other = root.join("g-00001-of-00001.gguf");
            write_fixture(&other, 2, &[]);
            let l = refset::fixture::line(&other).expect("the other fixture's line");
            l.strip_prefix(refset::fixture::LINE_PREFIX)
                .expect("a fixture line")
                .to_string()
        };
        assert_ne!(ours, theirs);
        let data = root.join("data");
        let open = |set: &str| fixture_set_in(&data, "c: ik head", &TEST_FAMILY, set);

        let e = open("fx_set").expect_err("no set in place");
        assert!(matches!(e, FixtureSetError::Missing { .. }), "{e:?}");
        assert_eq!(
            e.to_string(),
            format!(
                "fixture oracle c: ik head: set {} missing; dump it with `{RECIPE}`",
                data.join("fx_set").display()
            )
        );

        write_set(&data.join("fx_set"), &first_text, ours, "abc12345", true);
        assert_eq!(
            open("fx_set").expect("a set of this fixture"),
            data.join("fx_set")
        );

        write_set(&data.join("fx_set"), &first_text, &theirs, "abc12345", true);
        let e = open("fx_set").expect_err("another generation of the fixture");
        assert!(matches!(e.cause(), Some(RefError::Stale { .. })), "{e:?}");
        let text = e.to_string();
        assert!(
            text.starts_with("fixture oracle c: ik head: stale set: ")
                && text.contains(&format!(
                    "dumped from {}{theirs}",
                    refset::fixture::LINE_PREFIX
                ))
                && text.contains(&format!(
                    "the tree runs {}{ours}",
                    refset::fixture::LINE_PREFIX
                ))
                && text.ends_with(&format!("dump it again with `{RECIPE}`")),
            "{text}"
        );

        write_set(&data.join("fx_set"), &first_text, ours, "49ef19d0", true);
        let e = open("fx_set").expect_err("another ik build");
        assert!(matches!(e.cause(), Some(RefError::Foreign { .. })), "{e:?}");
        assert!(e.to_string().contains("foreign set: "), "{e}");

        write_set(&data.join("fx_set"), &first_text, ours, "abc12345", false);
        let e = open("fx_set").expect_err("a set with no trailer");
        assert!(
            matches!(e.cause(), Some(RefError::Unfinished { .. })),
            "{e:?}"
        );
        assert!(e.to_string().contains("unfinished set: "), "{e}");

        write_set(&data.join("fx_set"), &first_text, ours, "abc12345", true);
        let manifest = data.join("fx_set").join("MANIFEST.tsv");
        let text = std::fs::read_to_string(&manifest).expect("the manifest");
        std::fs::write(&manifest, text.replace("ADD", "ADD\textra")).expect("the manifest");
        let e = open("fx_set").expect_err("a row of another width");
        assert!(
            matches!(e.cause(), Some(RefError::Malformed { .. })),
            "{e:?}"
        );
        assert!(e.to_string().contains("malformed set: "), "{e}");

        std::fs::remove_file(&manifest).expect("the manifest");
        let e = open("fx_set").expect_err("a set directory with no manifest");
        assert!(matches!(e, FixtureSetError::Missing { .. }), "{e:?}");

        std::fs::remove_dir_all(&root).expect("the temp directory");
    }

    /// The refusals that need no set on disk: a real family would open any generation of the
    /// fixture, a set of another family is not this one's, and a fixture file that is not there
    /// is named as the fixture, not as the set (the set is in place here).
    /// Mutant: the identity check dropped, or `Missing` of the fixture read as the set's.
    #[test]
    fn a_clause_names_the_family_and_the_fixture_it_needs() {
        let data = temp("family");
        write_set(
            &data.join("fx_set"),
            "/fixtures/testa/f-00001-of-00001.gguf",
            "k=v",
            "abc12345",
            true,
        );

        let e = fixture_set_in(&data, "c", &REAL_FAMILY, "fx_set").expect_err("a real family");
        assert!(
            matches!(e, FixtureSetError::NotFixtureFamily { .. }),
            "{e:?}"
        );
        assert!(e.to_string().contains(REAL_FAMILY.name), "{e}");

        let e = fixture_set_in(&data, "c", &TEST_FAMILY, "fx_nope").expect_err("another set");
        assert!(matches!(e, FixtureSetError::NotInFamily { .. }), "{e:?}");
        assert!(
            e.to_string().contains("fx_nope") && e.to_string().contains("fx-test"),
            "{e}"
        );

        let e = fixture_set_in(&data, "c: ik head", &NO_FIXTURE_FAMILY, "fx_set")
            .expect_err("no fixture file");
        assert!(matches!(e.cause(), Some(RefError::Missing { .. })), "{e:?}");
        let text = e.to_string();
        assert!(
            text.starts_with("fixture oracle c: ik head: the fixture file is missing: ")
                && text.contains("/fixtures/testa")
                && !text.contains(" missing; dump it with"),
            "{text}"
        );

        std::fs::remove_dir_all(&data).expect("the temp directory");
    }
}
