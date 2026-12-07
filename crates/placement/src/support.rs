//! The support table: for every family a backend serves, what it attaches of the common owners
//! (the host tier, the NVMe tier, the tier card and node, the expert stream, adaptive residency,
//! the prompt stream, prefix checkpoints, the three drafts, parallel slots, the context fit, the K/V
//! floor, tool calls and images). One row a (family, backend), one [`Cell`] an owner: [`Cell::Attached`] names
//! the call site, [`Cell::NotApplicable`] the architecture or placement fact that makes it so, and
//! [`Cell::Missing`] what is off, with the [`Waiver`] a family's first release needs for it.
//!
//! The table cannot claim an attach the code does not make: an attached cell names a file among
//! its row's [`Row::paths`] and a needle (`by`) that matches its owner's [`Owner::witness`], and
//! `tools/support.py check` (in `just mac-static` and `contrib-check --tier t0`) holds the needle to
//! a code line of that file, comments, string bodies and `use` statements blanked. An owner whose
//! witness only an attach writes ([`Owner::stale`]) also holds the other direction: a row that is
//! not attached there may not hold the witness in a file no other row lists. A witness names the
//! common builder too where one attaches the owner for the family (the NVMe tier's
//! `model::host_run` and the `hosted_hybrid_*` that call it), so an attach the family gets by
//! calling it is seen in the family's own file. Deleting an attach turns its
//! cell red; writing `Attached` where no code attaches turns it red; attaching an owner without
//! flipping its cell turns it red. Its rules over the table itself are this module's tests: a host
//! tier family streams its prompt or says the stream is missing ([`Row::stream_rule`]), every
//! program has its rows ([`backends`]), and the committed `docs/support.tsv` is [`tsv`] byte for
//! byte (`SUPPORT_BLESS=1 cargo test -p bloomery-placement support` rewrites it).
//!
//! `bloomery-serve --support` and `bloomery-serve-metal --support` print [`table`] (`--json`:
//! [`json`]) without reading a model. A release reads the table at its last tag against this one
//! (`tools/support.py release`): an owner attached there and not here is refused, a missing cell
//! of a family the last tag lacks needs its waiver, and every missing cell goes into the notes.

use crate::accepts::Program;

/// Where a row's family runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// `bloomery-serve` on an NVIDIA card.
    Cuda,
    /// `bloomery-serve-metal` on Apple silicon.
    Metal,
    /// `bloomery-serve --model host`: the host engine with no card.
    Cpu,
}

impl Backend {
    /// The backend's word in the table.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Backend::Cuda => "cuda",
            Backend::Metal => "metal",
            Backend::Cpu => "cpu",
        }
    }
}

/// The backends a program serves on: one row each in [`ROWS`]. Exhaustive, so a new program
/// names its backends (and gets its rows) before it builds.
#[must_use]
pub const fn backends(p: Program) -> &'static [Backend] {
    match p {
        Program::Qwen35Body | Program::Qwen38Body | Program::Inkling2Body => {
            &[Backend::Cuda, Backend::Metal]
        }
        Program::Host => &[Backend::Cpu],
        Program::Deepseek41Chain
        | Program::Qwen3moeBody
        | Program::Glm5nextBody
        | Program::Mimo2Body
        | Program::Solar2Body
        | Program::MiniMaxM3Body
        | Program::NemotronHBody
        | Program::NemotronHMoeBody
        | Program::GemmaEmbedding2Body
        | Program::Raon1Body
        | Program::KimiK3Body
        | Program::MuseSparkBody
        | Program::FlintBody
        | Program::MistralLarge4Body
        | Program::Hy4Body
        | Program::Ernie55Body
        | Program::ErgoBody => &[Backend::Cuda],
    }
}

/// A common owner a family attaches to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Host,
    Nvme,
    Node,
    Xstream,
    Residency,
    PromptStream,
    Checkpoint,
    DraftMtp,
    DraftBlock,
    DraftLookup,
    Parallel,
    Ctx,
    CtxFloor,
    Tools,
    Images,
}

/// How many owners a row has cells for.
pub const OWNERS: usize = 15;

impl Owner {
    /// Every owner, in the table's column order.
    pub const ALL: [Owner; OWNERS] = [
        Owner::Host,
        Owner::Nvme,
        Owner::Node,
        Owner::Xstream,
        Owner::Residency,
        Owner::PromptStream,
        Owner::Checkpoint,
        Owner::DraftMtp,
        Owner::DraftBlock,
        Owner::DraftLookup,
        Owner::Parallel,
        Owner::Ctx,
        Owner::CtxFloor,
        Owner::Tools,
        Owner::Images,
    ];

    /// The owner's key in the table.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Owner::Host => "host",
            Owner::Nvme => "nvme",
            Owner::Node => "node",
            Owner::Xstream => "xstream",
            Owner::Residency => "residency",
            Owner::PromptStream => "prompt_stream",
            Owner::Checkpoint => "checkpoint",
            Owner::DraftMtp => "draft_mtp",
            Owner::DraftBlock => "draft_block",
            Owner::DraftLookup => "draft_lookup",
            Owner::Parallel => "parallel",
            Owner::Ctx => "ctx",
            Owner::CtxFloor => "ctx_floor",
            Owner::Tools => "tools",
            Owner::Images => "images",
        }
    }

    /// What the owner is, in one line.
    #[must_use]
    pub const fn what(self) -> &'static str {
        match self {
            Owner::Host => {
                "routed experts on the host tier (crates/gpu/src/hybrid.rs, host/residency.rs)"
            }
            Owner::Nvme => {
                "the NVMe tier: experts the plan pages are read from the drive into an arena (host/nvtier.rs, attached by model::host_run)"
            }
            Owner::Node => {
                "the tier card and the Spark node leg (host/leg_tier.rs LegFamily, host/node.rs)"
            }
            Owner::Xstream => {
                "the expert stream ring of a prompt call (host/xstream.rs, BLOOMERY_XSTREAM)"
            }
            Owner::Residency => "adaptive expert residency (host/swap.rs, BLOOMERY_RESIDENCY)",
            Owner::PromptStream => {
                "the prompt stream: host experts moved onto the card in a prompt call (host/prompt_stream.rs)"
            }
            Owner::Checkpoint => {
                "prefix checkpoints of state a K/V keep cannot restore (checkpoint.rs)"
            }
            Owner::DraftMtp => "the MTP draft over the file's next-token layers",
            Owner::DraftBlock => {
                "the block draft (DSpark, DFlash) a seat serves (serve_seats/served.rs)"
            }
            Owner::DraftLookup => "the n-gram lookup draft (runtime/src/lookup.rs)",
            Owner::Parallel => "parallel slots: --parallel N sequences served",
            Owner::Ctx => {
                "placement sizing and the context: the common fit up to 262,144 (generate::choose_ctx)"
            }
            Owner::CtxFloor => {
                "the K/V floor: the plan spreads the routed experts at a floor below the serving context (BLOOMERY_KV_FLOOR; unset, KvDefault::SERVER, 8,192 positions) and the stores grow past it on demand (rooms fitted a page at a time, room/kv.rs fit_rooms; dense attention demotes card experts through the residency machine, selecting attention spills K/V to the host)"
            }
            Owner::Tools => {
                "tool calls: the chat surface reads the template's markup (serve ToolFormat)"
            }
            Owner::Images => {
                "image input where the family has a vision tower (vision_seat, --mmproj)"
            }
        }
    }

    /// The pattern (a Python `re` regex over a code line) an attached cell's needle matches.
    #[must_use]
    pub const fn witness(self) -> &'static str {
        match self {
            Owner::Host => r"\bHostResidency\b|\bHybrid<HostRun>",
            Owner::Nvme => {
                r"\bNvTier\b|\bmodel::host_run\(|\bhosted_hybrid_at\(|\bhosted_hybrid_tiered\("
            }
            Owner::Node => r"\bLegFamily\b|\bNodeFamily\b",
            Owner::Xstream => r"\bXStreamBody\b|\bXMode\b|\bSplitFacts\b",
            Owner::Residency => {
                r"residency: Residency\b|Residency::Mid\b|Residency::parse\w*|residency_pick\("
            }
            Owner::PromptStream => r"\bPromptStream\b|\bStreamSide\b|\bStreamFacts\b",
            Owner::Checkpoint => r"\bCheckpoints\b|\bprompt_marked\b",
            Owner::DraftMtp => {
                r"DraftWord::Mtp\b|Word::Mtp => true|const MTP: bool = true|\bMtpDraft\b"
            }
            Owner::DraftBlock => r"DraftWord::Dspark\b|Draft::Dspark\b|\bServedDraft\b",
            Owner::DraftLookup => {
                r"DraftWord::Lookup\b|Draft::Lookup\b|\bLookup::new\b|const DRAFTS: bool = true"
            }
            Owner::Parallel => {
                r"\bAutoSlots\b|const RESIDENT: bool = true|type Sequences = ResidentSequences"
            }
            Owner::Ctx => r"\bchoose_ctx\w*\(|\bfit_at\(",
            Owner::CtxFloor => {
                r"\bfit_rooms\(|\bresolve_kv\(|\bfrom_levers_with\(|\bKvDefault::SERVER\b|\bKvDefault::of\("
            }
            Owner::Tools => {
                r"\bToolFormat::|\bchat_of\(|\bchat_from_template\(|ChatSurface::read\("
            }
            Owner::Images => {
                r"\bvision_seat::|const PROJECTORS: &'static \[&'static str\] = &\[[a-z]|\bTowerMedia\b|image: true"
            }
        }
    }

    /// Whether the witness is written only by an attach, so that a row whose cell is not attached
    /// may not hold it in a file no other row lists. Not so for the MTP draft (a seat that refuses
    /// it names `DraftWord::Mtp`), the context (the fit is every seat's) and tool calls (every
    /// seat reads its chat surface).
    #[must_use]
    pub const fn stale(self) -> bool {
        !matches!(self, Owner::DraftMtp | Owner::Ctx | Owner::Tools)
    }
}

/// Who let a family's first release ship with a missing cell, when, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waiver {
    pub who: &'static str,
    /// `YYYY-MM-DD`.
    pub date: &'static str,
    pub reason: &'static str,
}

/// One owner of one row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    /// The family attaches the owner: `by` is a code line's text in the file `at`.
    Attached { at: &'static str, by: &'static str },
    /// The owner has nothing to do for this family: the fact that makes it so.
    NotApplicable(&'static str),
    /// The owner applies and the family does not attach it: what is off.
    Missing {
        note: &'static str,
        waiver: Option<Waiver>,
    },
}

impl Cell {
    /// The state's word in the table.
    #[must_use]
    pub const fn state(&self) -> &'static str {
        match self {
            Cell::Attached { .. } => "attached",
            Cell::NotApplicable(_) => "na",
            Cell::Missing { waiver: None, .. } => "missing",
            Cell::Missing {
                waiver: Some(_), ..
            } => "waived",
        }
    }

    #[must_use]
    pub const fn is_attached(&self) -> bool {
        matches!(self, Cell::Attached { .. })
    }
}

/// An attached cell.
const fn at(at: &'static str, by: &'static str) -> Cell {
    Cell::Attached { at, by }
}

/// A cell with nothing to attach.
const fn na(fact: &'static str) -> Cell {
    Cell::NotApplicable(fact)
}

/// A missing cell with no waiver.
const fn missing(note: &'static str) -> Cell {
    Cell::Missing { note, waiver: None }
}

/// A missing cell a family's first release ships with: `who` let it, on `date`, for `reason`.
#[must_use]
pub const fn waived(
    note: &'static str,
    who: &'static str,
    date: &'static str,
    reason: &'static str,
) -> Cell {
    Cell::Missing {
        note,
        waiver: Some(Waiver { who, date, reason }),
    }
}

/// One family on one backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub program: Program,
    pub backend: Backend,
    /// The files and directories (ending `/`) that hold the family's code on this backend: its
    /// body, its seat, its reader, and the shared seat files it runs through. An attached cell's
    /// file is one of them.
    pub paths: &'static [&'static str],
    /// One cell an owner, in [`Owner::ALL`]'s order.
    pub cells: [Cell; OWNERS],
}

impl Row {
    /// The family's word ([`Program::name`]).
    #[must_use]
    pub const fn family(&self) -> &'static str {
        self.program.name()
    }

    /// The cell of `owner`.
    #[must_use]
    pub const fn cell(&self, owner: Owner) -> &Cell {
        &self.cells[owner as usize]
    }

    /// The fact rule: a row whose placement can put routed experts on the host tier (its host
    /// cell attached) streams its prompt or says the stream is missing. `Err` names the row.
    ///
    /// # Errors
    /// The row's prompt stream cell is not applicable while its host tier is attached.
    pub fn stream_rule(&self) -> Result<(), String> {
        match (self.cell(Owner::Host), self.cell(Owner::PromptStream)) {
            (Cell::Attached { .. }, Cell::NotApplicable(fact)) => Err(format!(
                "{} {}: the host tier is attached, so the prompt stream applies (attach it or \
                 write it missing), not \"{fact}\"",
                self.family(),
                self.backend.word()
            )),
            _ => Ok(()),
        }
    }
}

/// A row: the program, the backend, its paths, and one cell an owner in the table's order (a
/// cell left out or out of order does not build).
macro_rules! row {
    ($program:ident, $backend:ident, [$($path:literal),* $(,)?], {
        host: $host:expr,
        nvme: $nvme:expr,
        node: $node:expr,
        xstream: $xstream:expr,
        residency: $residency:expr,
        prompt_stream: $prompt_stream:expr,
        checkpoint: $checkpoint:expr,
        draft_mtp: $draft_mtp:expr,
        draft_block: $draft_block:expr,
        draft_lookup: $draft_lookup:expr,
        parallel: $parallel:expr,
        ctx: $ctx:expr,
        ctx_floor: $ctx_floor:expr,
        tools: $tools:expr,
        images: $images:expr $(,)?
    }) => {
        Row {
            program: Program::$program,
            backend: Backend::$backend,
            paths: &[$($path),*],
            cells: [
                $host, $nvme, $node, $xstream, $residency, $prompt_stream, $checkpoint,
                $draft_mtp, $draft_block, $draft_lookup, $parallel, $ctx, $ctx_floor, $tools,
                $images,
            ],
        }
    };
}

/// Every served family on every backend it serves on.
pub const ROWS: &[Row] = &[
    row!(Deepseek41Chain, Cuda, [
        "crates/gpu-deepseek41/",
        "crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs",
        "crates/gpu-gates/src/bin/shared/ds41_place.rs",
        "crates/model/src/arch/deepseek41/",
        "crates/app/src/arch/deepseek41/",
    ], {
        host: at("crates/gpu-deepseek41/src/body.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu-deepseek41/src/body.rs", "NvTier"),
        node: at("crates/gpu-deepseek41/src/body.rs", "NodeFamily"),
        xstream: at("crates/gpu-deepseek41/src/prompt_walk.rs", "SplitFacts"),
        residency: at("crates/gpu-deepseek41/src/body.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-deepseek41/src/prompt_walk.rs", "PromptStream::start_split("),
        checkpoint: missing("keeps a prefix by its own rule (body/seq.rs keep_why) over its windowed and compressed rows, not the common Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "Draft::Dspark"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "Draft::Lookup"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/ds41_place.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu-deepseek41/src/body.rs", "fit_rooms("),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "ChatSurface::read("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "vision_seat::"),
    }),
    row!(Qwen3moeBody, Cuda, [
        "crates/gpu/src/arch/qwen3moe/body.rs",
        "crates/gpu/src/arch/qwen3moe/placed.rs",
        "crates/gpu/src/arch/qwen3moe/tier_leg.rs",
        "crates/gpu/src/arch/qwen3moe/hostleg.rs",
        "crates/gpu/src/arch/qwen3moe/swap.rs",
        "crates/gpu/src/arch/qwen3moe/prefill.rs",
        "crates/gpu/src/arch/qwen3moe/wide.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs",
        "crates/gpu-gates/src/bin/shared/qwen3moe_place.rs",
        "crates/model/src/arch/qwen3moe/",
        "crates/app/src/arch/qwen3moe/",
    ], {
        host: at("crates/gpu/src/arch/qwen3moe/placed.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu/src/arch/qwen3moe/placed.rs", "model::host_run("),
        node: at("crates/gpu/src/arch/qwen3moe/placed.rs", "NodeFamily"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: missing("no residency word reaches the Qwen3-30B-A3B body (body.rs opens its glue off)"),
        prompt_stream: at("crates/gpu/src/arch/qwen3moe/placed.rs", "PromptStream"),
        checkpoint: na("attention only (every layer GQA over its own K/V, no window): a prefix is its K/V rows"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "ServedDraft"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "Draft::Lookup"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/qwen3moe_place.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "ChatSurface::read("),
        images: na("Qwen3-30B-A3B has no image input: the qwen3 seat refuses --mmproj for its files by name"),
    }),
    row!(Qwen35Body, Cuda, [
        "crates/gpu/src/arch/qwen3moe/body35.rs",
        "crates/gpu/src/arch/qwen3moe/body35_slots.rs",
        "crates/gpu/src/arch/qwen3moe/mtp35.rs",
        "crates/gpu/src/arch/qwen3moe/swap35.rs",
        "crates/gpu/src/arch/qwen3moe/taps35.rs",
        "crates/gpu/src/arch/qwen3moe/placed.rs",
        "crates/gpu/src/arch/qwen3moe/tier_leg.rs",
        "crates/gpu/src/arch/qwen3moe/hostleg.rs",
        "crates/gpu/src/arch/qwen3moe/image.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs",
        "crates/gpu-gates/src/bin/shared/qwen3moe_place.rs",
        "crates/model/src/arch/qwen35moe/",
        "crates/app/src/arch/qwen3moe/",
    ], {
        host: at("crates/gpu/src/arch/qwen3moe/placed.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu/src/arch/qwen3moe/placed.rs", "model::host_run("),
        node: at("crates/gpu/src/arch/qwen3moe/placed.rs", "NodeFamily"),
        xstream: at("crates/gpu/src/arch/qwen3moe/body35.rs", "XMode"),
        residency: at("crates/gpu/src/arch/qwen3moe/body35.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu/src/arch/qwen3moe/body35.rs", "PromptStream"),
        checkpoint: at("crates/gpu/src/arch/qwen3moe/body35.rs", "Checkpoints"),
        draft_mtp: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "Word::Mtp => true"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "ServedDraft"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "Draft::Lookup"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/qwen3moe_place.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "ChatSurface::read("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "vision_seat::"),
    }),
    row!(Qwen38Body, Cuda, [
        "crates/gpu/src/arch/qwen3moe/body38.rs",
        "crates/gpu/src/arch/qwen3moe/card38.rs",
        "crates/gpu/src/arch/qwen3moe/mtp38.rs",
        "crates/gpu/src/arch/qwen3moe/plan38.rs",
        "crates/gpu/src/arch/qwen3moe/program38.rs",
        "crates/gpu/src/arch/qwen3moe/scratch38.rs",
        "crates/gpu/src/arch/qwen3moe/swap38.rs",
        "crates/gpu/src/arch/qwen3moe/tier38.rs",
        "crates/gpu/src/arch/qwen3moe/wide38.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/qwen38_folder.rs",
        "crates/gpu-gates/src/bin/shared/qwen38_place.rs",
        "crates/model/src/arch/qwen35moe/",
    ], {
        host: at("crates/gpu/src/arch/qwen3moe/body38.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu/src/arch/qwen3moe/body38.rs", "NvTier"),
        node: at("crates/gpu/src/arch/qwen3moe/tier38.rs", "NodeFamily"),
        xstream: at("crates/gpu/src/arch/qwen3moe/body38.rs", "XMode"),
        residency: at("crates/gpu/src/arch/qwen3moe/body38.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu/src/arch/qwen3moe/body38.rs", "PromptStream"),
        checkpoint: at("crates/gpu/src/arch/qwen3moe/body38.rs", "Checkpoints"),
        draft_mtp: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "DraftWord::Mtp"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "DraftWord::Dspark"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "DraftWord::Lookup"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/qwen38_place.rs", "choose_ctx_of("),
        ctx_floor: at("crates/gpu/src/arch/qwen3moe/body38.rs", "fit_rooms("),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "ChatSurface::read("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "vision_seat::"),
    }),
    row!(Glm5nextBody, Cuda, [
        "crates/gpu-glm5next/",
        "crates/gpu-gates/src/bin/shared/serve_seats/glm.rs",
        "crates/gpu-gates/src/bin/shared/glm5next_place.rs",
        "crates/model/src/arch/glm5next/",
        "crates/app/src/arch/glm5next/",
    ], {
        host: at("crates/gpu-glm5next/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-glm5next/src/body.rs", "NvTier"),
        node: at("crates/gpu-glm5next/src/tier.rs", "LegFamily"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: at("crates/gpu-glm5next/src/body.rs", "residency: Residency"),
        prompt_stream: missing("host experts are served per layer, never moved onto the card during a prompt call"),
        checkpoint: at("crates/gpu-glm5next/src/body.rs", "Checkpoints"),
        draft_mtp: at("crates/gpu-gates/src/bin/shared/serve_seats/glm.rs", "DraftWord::Mtp"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/glm.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/glm5next_place.rs", "choose_ctx_of("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/glm.rs", "ChatSurface::read("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/glm.rs", "vision_seat::"),
    }),
    row!(Mimo2Body, Cuda, [
        "crates/gpu-mimo2/",
        "crates/gpu-gates/src/bin/shared/serve_seats/mimo2.rs",
        "crates/gpu-gates/src/bin/shared/routed_legs/mimo2.rs",
        "crates/model/src/arch/mimo2/",
        "crates/app/src/arch/mimo2/",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-mimo2/src/body.rs", "HostResidency"),
        nvme: missing("the host run is built by HostRun::build, not model::host_run: no NVMe tier arena, paged experts are read through the file mapping"),
        node: at("crates/gpu-mimo2/src/tier.rs", "LegFamily"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: at("crates/gpu-mimo2/src/body.rs", "residency: Residency"),
        prompt_stream: missing("host experts are served per layer, never moved onto the card during a prompt call"),
        checkpoint: missing("sliding-window layers: a prefix is kept only through the live sequence (keep_query), no checkpoint"),
        draft_mtp: missing("the file carries next-token layers (model/src/arch/mimo2/spec.rs); the seat serves no MTP draft"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/mimo2.rs", "const RESIDENT: bool = true"),
        ctx: at("crates/gpu-gates/src/bin/shared/routed_legs/mimo2.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/mimo2/place.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(Solar2Body, Cuda, [
        "crates/gpu-solar2/",
        "crates/gpu-gates/src/bin/shared/serve_seats/solar2.rs",
        "crates/model/src/arch/solar2/",
        "crates/app/src/arch/solar2/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-solar2/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-solar2/src/body.rs", "hosted_hybrid_tiered("),
        node: at("crates/gpu-solar2/src/tier.rs", "LegFamily"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: at("crates/gpu-solar2/src/body.rs", "residency: Residency"),
        prompt_stream: missing("host experts are served per layer, never moved onto the card during a prompt call"),
        checkpoint: at("crates/gpu-solar2/src/body.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/solar2/place.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(MiniMaxM3Body, Cuda, [
        "crates/gpu-minimaxm3/",
        "crates/gpu-gates/src/bin/shared/serve_seats/minimaxm3.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/minimaxm3_folder.rs",
        "crates/model/src/arch/minimaxm3/",
        "crates/app/src/arch/minimaxm3/",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-minimaxm3/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-minimaxm3/src/body.rs", "hosted_hybrid_tiered("),
        node: at("crates/gpu-minimaxm3/src/tier.rs", "LegFamily"),
        xstream: at("crates/gpu-minimaxm3/src/stream.rs", "SplitFacts"),
        residency: at("crates/gpu-minimaxm3/src/body.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-minimaxm3/src/stream.rs", "StreamFacts"),
        checkpoint: na("attention only (GQA, no window): a prefix is its K/V rows"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/minimaxm3.rs", "const RESIDENT: bool = true"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/minimaxm3/place.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(NemotronHBody, Cuda, [
        "crates/gpu/src/arch/nemotron_h/",
        "crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs",
        "crates/model/src/arch/nemotron_h/",
    ], {
        host: na("a dense trunk: no routed experts, so no expert leaves the card"),
        nvme: na("a dense trunk: no routed experts, so no expert leaves the card"),
        node: na("a dense trunk: no routed experts, so no expert leaves the card"),
        xstream: na("a dense trunk: no routed experts, so no expert leaves the card"),
        residency: na("a dense trunk: no routed experts, so no expert leaves the card"),
        prompt_stream: na("a dense trunk: no routed experts, so no expert leaves the card"),
        checkpoint: missing("Mamba-2 state: only the whole held sequence continues, no checkpoint of a prefix"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "choose_ctx("),
        ctx_floor: na("a dense trunk: no routed experts, so no expert leaves the card"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "ChatSurface::read("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(NemotronHMoeBody, Cuda, [
        "crates/gpu/src/arch/nemotron_h_moe/",
        "crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs",
        "crates/model/src/arch/nemotron_h_moe/",
    ], {
        host: at("crates/gpu/src/arch/nemotron_h_moe/placed.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu/src/arch/nemotron_h_moe/placed.rs", "model::host_run("),
        node: missing("no LegFamily: the tier card and the Spark node do not serve its experts"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: missing("the body opens with Residency::Off only: no residency machine"),
        prompt_stream: missing("host experts are served per layer, never moved onto the card during a prompt call"),
        checkpoint: missing("Mamba-2 state: only the whole held sequence continues, no checkpoint of a prefix"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "ChatSurface::read("),
        images: missing("crates/vision reads the RADIO tower (nemotron_omni projector); the nemotron seat takes no --mmproj"),
    }),
    row!(GemmaEmbedding2Body, Cuda, [
        "crates/gpu-gemma-embedding2/",
        "crates/gpu-gates/src/side_seat.rs",
        "crates/gpu-gates/src/side_seat/",
        "crates/model/src/arch/gemma_embedding2/",
    ], {
        host: na("an encoder: one pass a request, no token generated; a dense trunk: no routed experts, so no expert leaves the card"),
        nvme: na("a dense trunk: no routed experts, so no expert leaves the card"),
        node: na("a dense trunk: no routed experts, so no expert leaves the card"),
        xstream: na("a dense trunk: no routed experts, so no expert leaves the card"),
        residency: na("a dense trunk: no routed experts, so no expert leaves the card"),
        prompt_stream: na("a dense trunk: no routed experts, so no expert leaves the card"),
        checkpoint: na("an encoder: one pass a request, no token generated"),
        draft_mtp: na("an encoder: one pass a request, no token generated"),
        draft_block: na("an encoder: one pass a request, no token generated"),
        draft_lookup: na("an encoder: one pass a request, no token generated"),
        parallel: na("an encoder: one pass a request, no token generated"),
        ctx: na("an encoder: one pass a request, no token generated: a request's text is one pass of at most the trained context"),
        ctx_floor: na("an encoder: one pass a request, no token generated"),
        tools: na("an encoder: one pass a request, no token generated"),
        images: at("crates/gpu-gates/src/side_seat.rs", "vision_seat::"),
    }),
    row!(Raon1Body, Cuda, [
        "crates/gpu/src/arch/raon1/",
        "crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs",
        "crates/model/src/arch/raon1/",
        "crates/app/src/arch/raon1/",
    ], {
        host: na("whole on the card: its plan keeps nothing on the host tier"),
        nvme: na("whole on the card: its plan keeps nothing on the host tier"),
        node: na("whole on the card: its plan keeps nothing on the host tier"),
        xstream: na("whole on the card: its plan keeps nothing on the host tier"),
        residency: na("whole on the card: its plan keeps nothing on the host tier"),
        prompt_stream: na("whole on the card: its plan keeps nothing on the host tier"),
        checkpoint: at("crates/gpu/src/arch/raon1/body.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs", "DraftWord::Dspark"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs", "choose_ctx("),
        ctx_floor: na("whole on the card: its plan keeps nothing on the host tier"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs", "ChatSurface::read("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(KimiK3Body, Cuda, [
        "crates/gpu/src/arch/kimi_k3/",
        "crates/gpu-gates/src/bin/shared/serve_seats/kimi_k3.rs",
        "crates/model/src/arch/kimi_k3/",
        "crates/app/src/arch/kimi_k3/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu/src/arch/kimi_k3/body.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu/src/arch/kimi_k3/placed.rs", "hosted_hybrid_at("),
        node: at("crates/gpu/src/arch/kimi_k3/tier.rs", "LegFamily"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: at("crates/app/src/arch/kimi_k3/mod.rs", "residency: Residency"),
        prompt_stream: missing("host experts are served per layer, never moved onto the card during a prompt call"),
        checkpoint: at("crates/gpu/src/arch/kimi_k3/body.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu/src/arch/kimi_k3/body.rs", "fit_rooms("),
        tools: at("crates/model/src/arch/kimi_k3/spec.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(MuseSparkBody, Cuda, [
        "crates/gpu/src/arch/musespark/",
        "crates/gpu-gates/src/bin/shared/serve_seats/musespark.rs",
        "crates/model/src/arch/musespark/",
        "crates/app/src/arch/musespark/",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu/src/arch/musespark/body/placed.rs", "HostResidency"),
        nvme: at("crates/gpu/src/arch/musespark/body/placed.rs", "hosted_hybrid_at("),
        node: at("crates/gpu/src/arch/musespark/body/tier.rs", "LegFamily"),
        xstream: at("crates/gpu/src/arch/musespark/body/stream.rs", "XStreamBody"),
        residency: at("crates/gpu/src/arch/musespark/body.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu/src/arch/musespark/body.rs", "StreamSide"),
        checkpoint: missing("sliding-window half: a prefix is kept only through the live sequence (keep_query), no checkpoint"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/musespark/spec.rs", "ToolFormat::"),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(FlintBody, Cuda, [
        "crates/gpu-flint/",
        "crates/gpu-gates/src/bin/shared/serve_seats/flint.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid_draft.rs",
        "crates/model/src/arch/flint/",
        "crates/app/src/arch/flint/",
        "crates/app/src/arch/flint.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-flint/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-flint/src/body.rs", "hosted_hybrid_tiered("),
        node: at("crates/gpu-flint/src/tier.rs", "LegFamily"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: at("crates/gpu-flint/src/body.rs", "residency: Residency"),
        prompt_stream: missing("host experts are served per layer, never moved onto the card during a prompt call"),
        checkpoint: missing("windowed layers: a prefix is kept only through the live sequence (keep_query), no checkpoint"),
        draft_mtp: at("crates/gpu-gates/src/bin/shared/serve_seats/flint.rs", "const MTP: bool = true"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/app/src/arch/flint.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/flint/spec.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(MistralLarge4Body, Cuda, [
        "crates/gpu-mistrallarge4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs",
        "crates/model/src/arch/mistrallarge4/",
        "crates/app/src/arch/mistrallarge4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-mistrallarge4/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-mistrallarge4/src/body.rs", "hosted_hybrid_tiered("),
        node: at("crates/gpu-mistrallarge4/src/tier.rs", "LegFamily"),
        xstream: at("crates/gpu-mistrallarge4/src/stream.rs", "SplitFacts"),
        residency: at("crates/app/src/arch/mistrallarge4/mod.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-mistrallarge4/src/stream.rs", "StreamFacts"),
        checkpoint: na("MLA with no window: a prefix is its K/V rows"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "ServedDraft"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "Draft::Lookup"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "const RESIDENT: bool = true"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/mistrallarge4/spec.rs", "chat_of("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "const PROJECTORS: &'static [&'static str] = &[pixtral"),
    }),
    row!(Hy4Body, Cuda, [
        "crates/gpu-hy4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs",
        "crates/model/src/arch/hy4/",
        "crates/app/src/arch/hy4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-hy4/src/body.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu-hy4/src/placed.rs", "hosted_hybrid_at("),
        node: missing("no LegFamily: the tier card and the Spark node do not serve its experts"),
        xstream: at("crates/gpu-hy4/src/batch/pass.rs", "XStreamBody"),
        residency: at("crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-hy4/src/body.rs", "StreamSide"),
        checkpoint: at("crates/gpu-hy4/src/body.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/app/src/arch/hy4/mod.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu-hy4/src/rooms.rs", "fit_rooms("),
        tools: at("crates/model/src/arch/hy4/spec.rs", "ToolFormat::"),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs", "const PROJECTORS: &'static [&'static str] = &[vision"),
    }),
    row!(Ernie55Body, Cuda, [
        "crates/gpu-ernie55/",
        "crates/gpu-gates/src/bin/shared/serve_seats/ernie55.rs",
        "crates/model/src/arch/ernie55/",
        "crates/app/src/arch/ernie55/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-ernie55/src/body.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu-ernie55/src/placed.rs", "hosted_hybrid_at("),
        node: missing("no LegFamily: the tier card and the Spark node do not serve its experts"),
        xstream: at("crates/gpu-ernie55/src/stream.rs", "XMode"),
        residency: at("crates/gpu-gates/src/bin/shared/serve_seats/ernie55.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-ernie55/src/body.rs", "StreamSide"),
        checkpoint: at("crates/gpu-ernie55/src/body.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/ernie55/spec.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(Inkling2Body, Cuda, [
        "crates/gpu/src/arch/inkling2/",
        "crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs",
        "crates/model/src/arch/inkling2/",
        "crates/app/src/arch/inkling2.rs",
    ], {
        host: at("crates/gpu/src/arch/inkling2/placed.rs", "HostResidency"),
        nvme: at("crates/gpu/src/arch/inkling2/placed.rs", "hosted_hybrid_at("),
        node: missing("no LegFamily: the tier card and the Spark node do not serve its experts"),
        xstream: at("crates/gpu/src/arch/inkling2/pass.rs", "impl XStreamBody for Body {"),
        residency: at("crates/gpu/src/arch/inkling2/body.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu/src/arch/inkling2/pass.rs", "xs: &'a mut StreamSide,"),
        checkpoint: at("crates/gpu/src/arch/inkling2/body.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "DraftWord::Dspark"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "DraftWord::Lookup"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu/src/arch/inkling2/rooms.rs", "fit_rooms("),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "ChatSurface::read("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "vision_seat::"),
    }),
    row!(ErgoBody, Cuda, [
        "crates/gpu-ergo/",
        "crates/gpu-gates/src/bin/shared/serve_seats/ergo.rs",
        "crates/model/src/arch/ergo/",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-ergo/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-ergo/src/body.rs", "hosted_hybrid_tiered("),
        node: missing("no LegFamily: the tier card and the Spark node do not serve its experts"),
        xstream: missing("no XStreamBody: BLOOMERY_XSTREAM split does not reach this body"),
        residency: missing("the seat picks no residency (ergo.rs residency returns None)"),
        prompt_stream: missing("host experts are served per layer, never moved onto the card during a prompt call"),
        checkpoint: missing("sliding-window layers: only the live sequence is cut back (cut_keeps), no checkpoint and no prompt cache"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/ergo/spec.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(Host, Cpu, [
        "crates/gpu-gates/src/bin/shared/serve_seats/host_seat.rs",
        "crates/model/src/arch/deepseek2/",
    ], {
        host: na("no card: the host engine runs the whole model"),
        nvme: na("no card: the host engine runs the whole model"),
        node: na("no card: the host engine runs the whole model"),
        xstream: na("no card: the host engine runs the whole model"),
        residency: na("no card: the host engine runs the whole model"),
        prompt_stream: na("no card: the host engine runs the whole model"),
        checkpoint: na("MLA latent K/V only, no window or recurrent state: a prefix is its K/V rows"),
        draft_mtp: na("DeepSeek-V2 files carry no next-token layer"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: missing("one sequence: --parallel above 1 is refused by name"),
        ctx: na("the host cache grows as positions are fed: no context is fitted, the trained context bounds it"),
        ctx_floor: na("no card: the host engine runs the whole model"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/host_seat.rs", "ChatSurface::read("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
    }),
    row!(Qwen35Body, Metal, [
        "crates/metal/src/arch/qwen3moe/",
        "crates/metal/src/session/",
        "crates/metal/src/arch/mod.rs",
        "crates/metal/src/bin/bloomery_serve_metal.rs",
        "crates/model/src/arch/qwen35moe/",
    ], {
        host: na("one pool of unified memory: every weight is resident, there is no host tier"),
        nvme: na("one pool of unified memory: every weight is resident, there is no host tier"),
        node: na("one pool of unified memory: every weight is resident, there is no host tier"),
        xstream: na("one pool of unified memory: every weight is resident, there is no host tier"),
        residency: na("one pool of unified memory: every weight is resident, there is no host tier"),
        prompt_stream: na("one pool of unified memory: every weight is resident, there is no host tier"),
        checkpoint: at("crates/metal/src/arch/qwen3moe/session.rs", "Checkpoints"),
        draft_mtp: at("crates/metal/src/arch/qwen3moe/session/mtp/host.rs", "MtpDraft"),
        draft_block: missing("no block draft on Metal"),
        draft_lookup: at("crates/metal/src/bin/bloomery_serve_metal.rs", "Lookup::new"),
        parallel: missing("one slot: --parallel is refused (64)"),
        ctx: missing("unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes"),
        ctx_floor: na("one pool of unified memory: every weight is resident, there is no host tier"),
        tools: at("crates/metal/src/bin/bloomery_serve_metal.rs", "ChatSurface::read("),
        images: missing("--mmproj takes qwen4exp files only (metal/src/arch/mod.rs DEFAULT image: false)"),
    }),
    row!(Qwen38Body, Metal, [
        "crates/metal/src/arch/qwen4exp/",
        "crates/metal/src/session/",
        "crates/metal/src/arch/mod.rs",
        "crates/metal/src/bin/bloomery_serve_metal.rs",
        "crates/model/src/arch/qwen35moe/",
    ], {
        host: na("one pool of unified memory: every weight is resident, there is no host tier"),
        nvme: na("one pool of unified memory: every weight is resident, there is no host tier"),
        node: na("one pool of unified memory: every weight is resident, there is no host tier"),
        xstream: na("one pool of unified memory: every weight is resident, there is no host tier"),
        residency: na("one pool of unified memory: every weight is resident, there is no host tier"),
        prompt_stream: na("one pool of unified memory: every weight is resident, there is no host tier"),
        checkpoint: at("crates/metal/src/arch/qwen4exp/session.rs", "Checkpoints"),
        draft_mtp: missing("the file carries next-token layers; the Metal qwen4exp session takes no draft (metal/src/arch/mod.rs draft: false)"),
        draft_block: missing("no block draft on Metal"),
        draft_lookup: missing("the Metal qwen4exp session takes no draft (draft: false)"),
        parallel: missing("one slot: --parallel is refused (64)"),
        ctx: missing("unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes"),
        ctx_floor: na("one pool of unified memory: every weight is resident, there is no host tier"),
        tools: at("crates/metal/src/bin/bloomery_serve_metal.rs", "ChatSurface::read("),
        images: at("crates/metal/src/arch/mod.rs", "image: true"),
    }),
    row!(Inkling2Body, Metal, [
        "crates/metal/src/arch/inkling2/",
        "crates/metal/src/session/",
        "crates/metal/src/arch/mod.rs",
        "crates/metal/src/bin/bloomery_serve_metal.rs",
        "crates/model/src/arch/inkling2/",
    ], {
        host: na("one pool of unified memory: every weight is resident, there is no host tier"),
        nvme: na("one pool of unified memory: every weight is resident, there is no host tier"),
        node: na("one pool of unified memory: every weight is resident, there is no host tier"),
        xstream: na("one pool of unified memory: every weight is resident, there is no host tier"),
        residency: na("one pool of unified memory: every weight is resident, there is no host tier"),
        prompt_stream: na("one pool of unified memory: every weight is resident, there is no host tier"),
        checkpoint: at("crates/metal/src/arch/inkling2/session.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no block draft on Metal"),
        draft_lookup: missing("the Metal inkling2 session takes no draft (metal/src/arch/mod.rs draft: false)"),
        parallel: missing("one slot: --parallel is refused (64)"),
        ctx: missing("unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes"),
        ctx_floor: na("one pool of unified memory: every weight is resident, there is no host tier"),
        tools: at("crates/metal/src/bin/bloomery_serve_metal.rs", "ChatSurface::read("),
        images: missing("the Metal inkling2 session takes no --mmproj (metal/src/arch/mod.rs image: false)"),
    }),
];

/// The header lines of [`tsv`].
const TSV_HEAD: &str = "# The support table (bloomery_placement::support): what each served family attaches of the \
common owners, per backend.\n# Generated: SUPPORT_BLESS=1 cargo test -p bloomery-placement support rewrites it; \
tools/support.py check holds it to the code, tools/support.py release to the last tag's.\n\
# owner<TAB>key<TAB>stale(0|1)<TAB>witness<TAB>what\n\
# row<TAB>family<TAB>backend<TAB>paths (space-separated; a directory ends /)\n\
# cell<TAB>family<TAB>backend<TAB>owner<TAB>state<TAB>a<TAB>b: attached a=file b=needle; na a=fact; \
missing a=note; waived a=note b=who|date|reason\n";

/// The table as tab-separated lines: the owners, then each row's paths and cells.
#[must_use]
pub fn tsv() -> String {
    let mut out = String::from(TSV_HEAD);
    for o in Owner::ALL {
        out.push_str(&format!(
            "owner\t{}\t{}\t{}\t{}\n",
            o.key(),
            u8::from(o.stale()),
            o.witness(),
            o.what()
        ));
    }
    for r in ROWS {
        out.push_str(&format!(
            "row\t{}\t{}\t{}\n",
            r.family(),
            r.backend.word(),
            r.paths.join(" ")
        ));
        for o in Owner::ALL {
            let (a, b) = match r.cell(o) {
                Cell::Attached { at, by } => (*at, (*by).to_owned()),
                Cell::NotApplicable(fact) => (*fact, String::new()),
                Cell::Missing { note, waiver } => (
                    *note,
                    waiver.map_or_else(String::new, |w| {
                        format!("{}|{}|{}", w.who, w.date, w.reason)
                    }),
                ),
            };
            out.push_str(&format!(
                "cell\t{}\t{}\t{}\t{}\t{a}\t{b}\n",
                r.family(),
                r.backend.word(),
                o.key(),
                r.cell(o).state()
            ));
        }
    }
    out
}

/// A cell's mark in [`table`].
const fn mark(cell: &Cell) -> &'static str {
    match cell {
        Cell::Attached { .. } => "yes",
        Cell::NotApplicable(_) => "-",
        Cell::Missing { waiver: None, .. } => "MISSING",
        Cell::Missing {
            waiver: Some(_), ..
        } => "waived",
    }
}

/// The short column heads of [`table`], in [`Owner::ALL`]'s order.
const HEADS: [&str; OWNERS] = [
    "host", "nvme", "node", "xstrm", "resid", "pstrm", "ckpt", "mtp", "block", "lookup", "par",
    "ctx", "floor", "tools", "image",
];

/// The table for a reader: a line a row (`yes` attached, `-` not applicable, `MISSING`, `waived`),
/// then every missing cell with its note, then what each column is.
#[must_use]
pub fn table() -> String {
    let width = |o: usize| HEADS[o].len().max(7);
    let mut out = String::from(
        "bloomery support table (docs/support.tsv; --support --json for every cell's site and fact)\n",
    );
    out.push_str(&format!("{:<18} {:<7}", "family", "backend"));
    for (i, h) in HEADS.iter().enumerate() {
        out.push_str(&format!(" {h:<w$}", w = width(i)));
    }
    out.push('\n');
    for r in ROWS {
        out.push_str(&format!("{:<18} {:<7}", r.family(), r.backend.word()));
        for (i, o) in Owner::ALL.iter().enumerate() {
            out.push_str(&format!(" {:<w$}", mark(r.cell(*o)), w = width(i)));
        }
        out.push('\n');
    }
    out.push_str("\nmissing:\n");
    for r in ROWS {
        for o in Owner::ALL {
            if let Cell::Missing { note, waiver } = r.cell(o) {
                out.push_str(&format!(
                    "  {} {} {}: {note}",
                    r.family(),
                    r.backend.word(),
                    o.key()
                ));
                if let Some(w) = waiver {
                    out.push_str(&format!(" (waived by {} {}: {})", w.who, w.date, w.reason));
                }
                out.push('\n');
            }
        }
    }
    out.push_str("\ncolumns:\n");
    for (i, o) in Owner::ALL.iter().enumerate() {
        out.push_str(&format!("  {:<6} {} — {}\n", HEADS[i], o.key(), o.what()));
    }
    out
}

/// `s` as a JSON string.
fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The table as one JSON document: `owners` (key, what) and `rows` (family, backend, and each
/// owner's cell: `state` and its `at`/`by`, `fact`, or `note` and `waiver`).
#[must_use]
pub fn json() -> String {
    let owners: Vec<String> = Owner::ALL
        .iter()
        .map(|o| {
            format!(
                "{{\"key\":{},\"what\":{}}}",
                quoted(o.key()),
                quoted(o.what())
            )
        })
        .collect();
    let rows: Vec<String> = ROWS
        .iter()
        .map(|r| {
            let cells: Vec<String> = Owner::ALL
                .iter()
                .map(|o| {
                    let c = r.cell(*o);
                    let body = match c {
                        Cell::Attached { at, by } => {
                            format!("\"at\":{},\"by\":{}", quoted(at), quoted(by))
                        }
                        Cell::NotApplicable(fact) => format!("\"fact\":{}", quoted(fact)),
                        Cell::Missing { note, waiver } => {
                            let w = waiver.map_or_else(
                                || "null".to_owned(),
                                |w| {
                                    format!(
                                        "{{\"who\":{},\"date\":{},\"reason\":{}}}",
                                        quoted(w.who),
                                        quoted(w.date),
                                        quoted(w.reason)
                                    )
                                },
                            );
                            format!("\"note\":{},\"waiver\":{w}", quoted(note))
                        }
                    };
                    format!(
                        "{}:{{\"state\":{},{body}}}",
                        quoted(o.key()),
                        quoted(c.state())
                    )
                })
                .collect();
            format!(
                "{{\"family\":{},\"backend\":{},\"cells\":{{{}}}}}",
                quoted(r.family()),
                quoted(r.backend.word()),
                cells.join(",")
            )
        })
        .collect();
    format!(
        "{{\"owners\":[{}],\"rows\":[{}]}}",
        owners.join(","),
        rows.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed table's path.
    const COMMITTED: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/support.tsv");

    /// `docs/support.tsv` is the registry's [`tsv`] byte for byte, so the table a tag carries is
    /// the one its binary prints. `SUPPORT_BLESS=1` rewrites it. FAIL-first: a cell flipped in
    /// [`ROWS`] (Inkling 2's prompt stream written attached) without the file is this test's red.
    #[test]
    fn the_committed_table_is_the_registry() {
        let want = tsv();
        match std::env::var("SUPPORT_BLESS").as_deref() {
            Ok("1") => std::fs::write(COMMITTED, &want).expect("write docs/support.tsv"),
            Ok(other) => panic!("SUPPORT_BLESS={other}: only 1 rewrites docs/support.tsv"),
            Err(_) => {}
        }
        let have = std::fs::read_to_string(COMMITTED).unwrap_or_default();
        assert!(
            have == want,
            "docs/support.tsv is not the registry's table: SUPPORT_BLESS=1 cargo test -p \
             bloomery-placement support rewrites it (first differing line: {:?})",
            have.lines().zip(want.lines()).find(|(a, b)| a != b)
        );
    }

    /// Every program has one row on each backend [`backends`] names, and no other row.
    #[test]
    fn every_program_has_its_rows() {
        for r in ROWS {
            assert!(
                backends(r.program).contains(&r.backend),
                "{} {}: a row on a backend `backends` does not name",
                r.family(),
                r.backend.word()
            );
            let same = ROWS
                .iter()
                .filter(|s| s.program == r.program && s.backend == r.backend)
                .count();
            assert_eq!(same, 1, "{} {}: {same} rows", r.family(), r.backend.word());
        }
        for r in ROWS {
            for b in backends(r.program) {
                assert!(
                    ROWS.iter()
                        .any(|s| s.program == r.program && s.backend == *b),
                    "{}: no {} row",
                    r.family(),
                    b.word()
                );
            }
        }
    }

    /// The fact rule over every row ([`Row::stream_rule`]). FAIL-first: Inkling 2's CUDA prompt
    /// stream written not applicable is red, while its host tier is attached.
    #[test]
    fn a_host_tier_family_streams_or_says_it_does_not() {
        for r in ROWS {
            r.stream_rule().unwrap();
        }
        let mut ink = *ROWS
            .iter()
            .find(|r| r.program == Program::Inkling2Body && r.backend == Backend::Cuda)
            .unwrap();
        assert!(ink.cell(Owner::Host).is_attached());
        ink.cells[Owner::PromptStream as usize] = na("whole on the card");
        let e = ink.stream_rule().unwrap_err();
        assert!(e.contains("inkling2 cuda"), "{e}");
    }

    /// An attached cell names a file under its row's paths, and no field holds a tab or a line
    /// break the table's lines would split on.
    #[test]
    fn cells_are_well_formed() {
        for r in ROWS {
            for o in Owner::ALL {
                let c = r.cell(o);
                let fields: Vec<&str> = match c {
                    Cell::Attached { at, by } => {
                        assert!(
                            r.paths
                                .iter()
                                .any(|p| at == p || (p.ends_with('/') && at.starts_with(p))),
                            "{} {} {}: {at} is none of the row's paths",
                            r.family(),
                            r.backend.word(),
                            o.key()
                        );
                        assert!(!by.trim().is_empty());
                        vec![at, by]
                    }
                    Cell::NotApplicable(fact) => vec![fact],
                    Cell::Missing { note, waiver } => {
                        let mut v = vec![*note];
                        if let Some(w) = waiver {
                            assert!(
                                w.date.len() == 10 && w.date.as_bytes()[4] == b'-',
                                "{}: waiver date {:?} is no YYYY-MM-DD",
                                r.family(),
                                w.date
                            );
                            v.extend([w.who, w.date, w.reason]);
                        }
                        v
                    }
                };
                for f in fields {
                    assert!(
                        !f.trim().is_empty(),
                        "{} {}: an empty field",
                        r.family(),
                        o.key()
                    );
                    assert!(
                        !f.contains(['\t', '\n', '|']) || matches!(c, Cell::Attached { .. }),
                        "{} {}: {f:?} holds a tab, a line break or a |",
                        r.family(),
                        o.key()
                    );
                    assert!(!f.contains(['\t', '\n']), "{f:?}");
                }
            }
        }
    }

    /// The printed forms carry every row: the table a line each, the JSON a family each.
    #[test]
    fn the_printed_forms_carry_every_row() {
        let t = table();
        let j = json();
        for r in ROWS {
            assert!(
                t.lines()
                    .any(|l| l.starts_with(r.family()) && l.contains(r.backend.word()))
            );
            assert!(j.contains(&format!(
                "{{\"family\":\"{}\",\"backend\":\"{}\"",
                r.family(),
                r.backend.word()
            )));
        }
        assert!(t.contains("inkling2 cuda node: no LegFamily"), "{t}");
        let w = waived("n", "lead", "2026-12-07", "r");
        assert_eq!(w.state(), "waived");
    }
}
