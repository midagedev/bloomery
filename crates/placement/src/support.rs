//! The support table: for every family a backend serves, what it attaches of the common owners
//! (the host tier, the NVMe tier, the tier card and node, the expert stream, adaptive residency,
//! the prompt stream, prefix checkpoints, the three drafts, parallel slots, the context fit, the K/V
//! floor, tool calls, images, and the cache and slot owners: the prompt cache, slot files, K/V
//! sharing between slots, drafting under sampling, the K/V give-back and the prefix cut). One row
//! a (family, backend), one [`Cell`] an owner: [`Cell::Attached`] names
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
//! program has its rows ([`backends`]), a cell that stands on another says so ([`Row::follow_rule`]),
//! every owner a refusal message names is a column, and the committed `docs/support.tsv` is [`tsv`]
//! byte for byte (`SUPPORT_BLESS=1 cargo test -p bloomery-placement support` rewrites it).
//! `docs/support.md`, the table as a page, is `tools/support.py render`'s, held by `check`.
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
        | Program::NemotronDecisionBody
        | Program::Raon1Body
        | Program::KimiK3Body
        | Program::MuseSparkBody
        | Program::FlintBody
        | Program::MistralLarge4Body
        | Program::Hy4Body
        | Program::Ernie55Body
        | Program::ErgoBody
        | Program::Mistral5Body
        | Program::GlmLoopBody
        | Program::Ling33Body
        | Program::GlimmerBody => &[Backend::Cuda],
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
    PromptCache,
    SlotFile,
    CacheFile,
    KvShare,
    DraftSampled,
    Giveback,
    Cut,
}

/// How many owners a row has cells for.
pub const OWNERS: usize = 22;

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
        Owner::PromptCache,
        Owner::SlotFile,
        Owner::CacheFile,
        Owner::KvShare,
        Owner::DraftSampled,
        Owner::Giveback,
        Owner::Cut,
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
            Owner::PromptCache => "prompt_cache",
            Owner::SlotFile => "slot_file",
            Owner::CacheFile => "cache_file",
            Owner::KvShare => "kv_share",
            Owner::DraftSampled => "draft_sampled",
            Owner::Giveback => "giveback",
            Owner::Cut => "cut",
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
            Owner::PromptCache => {
                "the prompt cache: the seat saves a finished sequence's state in host RAM (Seat::snapshot, --cache-ram) and a later request with the same prefix resumes from it; a Metal target's resume reads its byte form back (Target::seq_bytes_mut)"
            }
            Owner::SlotFile => {
                "slot files: the seat writes a slot's sequence state to a file and reads it back (Seat::save_state and restore_state, --slot-save-path); a Metal target's file holds its byte form (Target::seq_bytes)"
            }
            Owner::CacheFile => {
                "cache files: the seat writes a cached state's bytes (Saved::write_state) and reads them back as a state a resume puts back (Seat::read_saved), so POST /cache/save and /cache/load keep a named cache across a restart (--slot-save-path); a Metal target's bytes are its byte form (Target::seq_bytes)"
            }
            Owner::KvShare => {
                "K/V sharing between slots: a second slot takes a common prefix from the first slot's rows instead of prefilling it (Seat::share_keep and share_prefix)"
            }
            Owner::DraftSampled => {
                "drafting under sampling: a request with temperature above 0 runs the draft too (Seat::drafts_sampled), not the plain step"
            }
            Owner::Giveback => {
                "K/V give-back: --kv-giveback reset restores the card experts a long sequence demoted for its K/V pages when a reset ends the sequence (set_kv_giveback); applies where the plan fits K/V rooms (ctx_floor)"
            }
            Owner::Cut => {
                "prefix cut: a request that diverges inside the held sequence keeps the shared prefix (Keep::keepable and cut); how deep (any position, a checkpoint, the ring's reach) is in the call site"
            }
        }
    }

    /// The pattern (a Python `re` regex over a code line) an attached cell's needle matches.
    #[must_use]
    pub const fn witness(self) -> &'static str {
        match self {
            Owner::Host => r"\bHostResidency\b|\bHybrid<HostRun>",
            Owner::Nvme => r"\bNvTier\b|\bmodel::host_run\(|\bhosted_hybrid_(at|cols|tiered)\(",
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
                r"\bAutoSlots\b|const RESIDENT: bool = true|type Sequences = ResidentSequences|\bSwapEngine::new\("
            }
            Owner::Ctx => r"\bchoose_ctx\w*\(|\bfit_at\(",
            Owner::CtxFloor => {
                r"\bfit_rooms\(|\bTierRooms for\b|\bresolve_kv\(|\bfrom_levers_with\(|\bKvDefault::SERVER\b|\bKvDefault::of\("
            }
            Owner::Tools => {
                r"\bToolFormat::|\bchat_of\(|\bchat_from_template\(|ChatSurface::read\("
            }
            Owner::Images => {
                r"\bvision_seat::|const PROJECTORS: &'static \[&'static str\] = &\[[a-z]|\bTowerMedia\b|\bimpl PromptMedia for\b|image: true"
            }
            Owner::PromptCache => {
                r"&a\.cache, true\)|\btakes_cache_ram\(|\bfn seq_bytes_mut\(&mut self\) -> Option<&mut dyn runtime::seqbytes::SeqBytes>"
            }
            Owner::SlotFile => {
                r"\bfn save_state\(&mut self, out: &mut dyn Write\)|\bfn seq_bytes\(&self\) -> Option<&dyn runtime::seqbytes::SeqBytes>"
            }
            Owner::CacheFile => {
                r"\bfn read_saved\(|\bfn seq_bytes\(&self\) -> Option<&dyn runtime::seqbytes::SeqBytes>"
            }
            Owner::KvShare => r"\bfn share_prefix\(&mut self, from: usize, n: usize\)",
            Owner::DraftSampled => r"\bfn drafts_sampled\(&self\) -> bool",
            Owner::Giveback => r"\bset_kv_giveback\(",
            Owner::Cut => {
                r"\bfn keepable\(|\bkeep_positions\(|\bkeep_point\(|\bcut_keeps\(|\bkeepable_at\(|\bcut_checkpointed\(|\bn\.min\(self\.pos\(\)\)"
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
    /// What starts the family as a reader types it: `--model` and the seat's word
    /// (`serve_seats::SEATS`), `--embd-model` for the side model, or the Mac server's name.
    pub start: &'static str,
    /// The models the family serves on this backend, newest first, as a reader knows them. This
    /// is the one place the page (`docs/support.md`) and `--support` take a row's name from: a
    /// model the README's seat tables or `docs/models.md` name has a row here
    /// ([`tests::every_model_the_docs_name_has_a_row`]).
    pub names: &'static [&'static str],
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

impl Row {
    /// The rules between a row's cells: a cell that stands on another says so. Drafting under
    /// sampling applies where a draft is attached and nowhere else; the K/V give-back applies
    /// where the plan fits K/V rooms (the K/V floor attached) and nowhere else; sharing K/V between
    /// slots applies where there are slots (parallel attached) and nowhere else. `Err` names the
    /// row and the cell.
    ///
    /// # Errors
    /// A cell is not applicable where the cell it stands on is attached, or applies where it is not.
    pub fn follow_rule(&self) -> Result<(), String> {
        let attached = |o: Owner| self.cell(o).is_attached();
        let not_applicable = |o: Owner| matches!(self.cell(o), Cell::NotApplicable(_));
        let any_draft = attached(Owner::DraftMtp)
            || attached(Owner::DraftBlock)
            || attached(Owner::DraftLookup);
        for (owner, applies, because) in [
            (Owner::DraftSampled, any_draft, "a draft is attached"),
            (
                Owner::Giveback,
                attached(Owner::CtxFloor),
                "the K/V floor is attached",
            ),
            (
                Owner::KvShare,
                attached(Owner::Parallel),
                "parallel slots are attached",
            ),
        ] {
            if applies == not_applicable(owner) {
                return Err(format!(
                    "{} {} {}: it applies exactly where {because}, and here it is {}",
                    self.family(),
                    self.backend.word(),
                    owner.key(),
                    self.cell(owner).state()
                ));
            }
        }
        Ok(())
    }
}

/// A row: the program, the backend, its paths, and one cell an owner in the table's order (a
/// cell left out or out of order does not build).
macro_rules! row {
    ($program:ident, $backend:ident, $start:literal, [$($name:literal),+ $(,)?],
     [$($path:literal),* $(,)?], {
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
        images: $images:expr,
        prompt_cache: $prompt_cache:expr,
        slot_file: $slot_file:expr,
        cache_file: $cache_file:expr,
        kv_share: $kv_share:expr,
        draft_sampled: $draft_sampled:expr,
        giveback: $giveback:expr,
        cut: $cut:expr $(,)?
    }) => {
        Row {
            program: Program::$program,
            backend: Backend::$backend,
            start: $start,
            names: &[$($name),+],
            paths: &[$($path),*],
            cells: [
                $host, $nvme, $node, $xstream, $residency, $prompt_stream, $checkpoint,
                $draft_mtp, $draft_block, $draft_lookup, $parallel, $ctx, $ctx_floor, $tools,
                $images, $prompt_cache, $slot_file, $cache_file, $kv_share, $draft_sampled, $giveback,
                $cut,
            ],
        }
    };
}

/// Notes the cache and slot cells share.
const STUB_NO_CACHE: &str = "the seat's snapshot is a refusal stub (NO_CACHE) and its parser refuses --cache-ram by name: it runs no prompt cache";
const HYBRID_NO_CACHE: &str = "the one-chain seat's snapshot is the shared refusal stub (serve_seats/hybrid.rs no_cache) and its cache budget is 0: it runs no prompt cache";
const NO_CACHE_FILE: &str = "no read_saved: a cache file save or load answers 501 cache_unsupported (the Seat default refuses with Unsupported, and the seat names no cache identity)";
const NO_SLOT_FILE: &str = "no save_state or restore_state: a slot save or restore answers 501 (the Seat default refuses with Unsupported)";
const NO_SHARE: &str = "no share_keep or share_prefix: a second slot with the same prefix prefills it again (the Seat default shares nothing between slots)";
const POINTS_NO_SHARE: &str = "no share_keep or share_prefix: the body is cut at its checkpoints alone, and the common owner (checkpoint::pointed) puts a point back in the sequence that took it, never in another slot; the pooled keys are no room whose pages two slots could hold";
const ONE_SLOT_NO_SHARE: &str = "one sequence: there is no second slot to share with";
const GREEDY_DRAFT: &str = "the draft verifies greedy requests only: the seat has no drafts_sampled, so a request that samples takes the plain step";
const NO_DRAFT: &str =
    "no draft is attached (the three draft cells are off): nothing drafts a request that samples";
const NO_ROOMS: &str = "no K/V room past a floor (ctx_floor is not attached): the cache stays at its fitted size, so no room is given back";
const ENCODER: &str = "an encoder: one pass a request, no token generated";
const NO_SHARE_METAL: &str = "the Mac server's slots take one session in turns (serve::SwapEngine): only one slot's sequence is in the session at a time, so there are no two resident sequences to share K/V rows between";
const NO_ROOMS_UNIFIED: &str =
    "one pool of unified memory: no K/V room past a floor, so no room is given back";

/// Every served family on every backend it serves on.
pub const ROWS: &[Row] = &[
    row!(Deepseek41Chain, Cuda, "--model ds41", ["DeepSeek-V4.1-Flash"], [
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
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "&a.cache, true)"),
        slot_file: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "fn save_state(&mut self, out: &mut dyn Write)"),
        cache_file: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "fn read_saved("),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: at("crates/gpu-gates/src/bin/shared/serve_seats/ds41.rs", "set_kv_giveback(bloomery_gpu::KvGiveback::Reset)"),
        cut: at("crates/app/src/arch/deepseek41/mod.rs", "keep_point("),
    }),
    row!(Qwen3moeBody, Cuda, "--model qwen3", ["Qwen3-30B-A3B-Instruct-2507"], [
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
        prompt_cache: missing(STUB_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: missing(GREEDY_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/qwen3moe/mod.rs", "keep_positions("),
    }),
    row!(Qwen35Body, Cuda, "--model qwen3", ["Qwen3.8-27B", "Ornith-1.5-122B", "Ornith-1.5-35B-A3B", "MiniCPM-V 4.7 35B-A3B", "Sage-A1.5", "Qwen3.6-35B-A3B"], [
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
        prompt_cache: missing(STUB_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen3.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/qwen3moe/mod.rs", "fn keepable("),
    }),
    row!(Qwen38Body, Cuda, "--model qwen38", ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next"], [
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
        "crates/app/src/arch/qwen3moe/mod.rs",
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
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "&a.cache, true)"),
        slot_file: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "fn save_state(&mut self, out: &mut dyn Write)"),
        cache_file: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "fn read_saved("),
        kv_share: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "fn share_prefix(&mut self, from: usize, n: usize)"),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: at("crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs", "set_kv_giveback(bloomery_gpu::KvGiveback::Reset)"),
        cut: at("crates/app/src/arch/qwen3moe/mod.rs", "fn keepable("),
    }),
    row!(Glm5nextBody, Cuda, "--model glm", ["GLM-5.3-Flash"], [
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
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/glm.rs", "&a.cache, true)"),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/glm.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/glm5next/mod.rs", "fn keepable("),
    }),
    row!(Mimo2Body, Cuda, "--model mimo2", ["MiMo-V2.6-Flash"], [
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
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/mimo2.rs", "takes_cache_ram("),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/mimo2/mod.rs", "cut_keeps("),
    }),
    row!(Solar2Body, Cuda, "--model solar2", ["Solar-Open2-250B"], [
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
        parallel: at("crates/app/src/arch/solar2/mod.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/solar2/place.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: missing(HYBRID_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/solar2/mod.rs", "cut_checkpointed("),
    }),
    row!(MiniMaxM3Body, Cuda, "--model minimaxm3", ["MiniMax-M3.1-Flash", "MiniMax-M3"], [
        "crates/gpu-minimaxm3/",
        "crates/gpu-gates/src/bin/shared/serve_seats/minimaxm3.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/minimaxm3_folder.rs",
        "crates/model/src/arch/minimaxm3/",
        "crates/app/src/arch/minimaxm3/",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
        "crates/app/src/arch/mod.rs",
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
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/minimaxm3.rs", "takes_cache_ram("),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/mod.rs", "keep_positions("),
    }),
    row!(NemotronHBody, Cuda, "--model nemotron", ["Nemotron 3 Nano 4B"], [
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
        checkpoint: at("crates/gpu/src/arch/nemotron_h/body.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "choose_ctx("),
        ctx_floor: na("a dense trunk: no routed experts, so no expert leaves the card"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "ChatSurface::read("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: missing(STUB_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "cut_checkpointed("),
    }),
    row!(NemotronHMoeBody, Cuda, "--model nemotron", ["Nemotron 3.5 Super VL 120B-A12B", "Nemotron-3.5-Lightning 30B-A3B", "Nemotron 3.5 Bolt 74B-A9B", "Nemotron-Labs-Cascade-3-30B-A3B"], [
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
        checkpoint: at("crates/gpu/src/arch/nemotron_h_moe/body.rs", "Checkpoints"),
        draft_mtp: missing("Super VL's folder carries one next-token block that no load reads (skipped by name); the other files carry none"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "ChatSurface::read("),
        images: missing("crates/vision reads the RADIO tower (nemotron_omni projector); the nemotron seat takes no --mmproj, and Super VL's folder's own tower is skipped by name"),
        prompt_cache: missing(STUB_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/gpu-gates/src/bin/shared/serve_seats/nemotron.rs", "cut_checkpointed("),
    }),
    row!(GemmaEmbedding2Body, Cuda, "--embd-model", ["EmbeddingGemma 2", "EmbeddingGemma v1"], [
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
        prompt_cache: na(ENCODER),
        slot_file: na(ENCODER),
        cache_file: na(ENCODER),
        kv_share: na(ENCODER),
        draft_sampled: na(ENCODER),
        giveback: na(ENCODER),
        cut: na(ENCODER),
    }),
    row!(NemotronDecisionBody, Cuda, "--model decide", ["Nemotron 3.5 Decision 8B"], [
        "crates/gpu-nemotron-decision/",
        "crates/gpu-gates/src/bin/shared/nemotron_decision_seat.rs",
        "crates/model/src/arch/nemotron_decision.rs",
        "crates/decision/src/nemotron.rs",
    ], {
        host: na("a dense trunk: no routed experts, so no expert leaves the card"),
        nvme: na("a dense trunk: no routed experts, so no expert leaves the card"),
        node: na("a dense trunk: no routed experts, so no expert leaves the card"),
        xstream: na("a dense trunk: no routed experts, so no expert leaves the card"),
        residency: na("a dense trunk: no routed experts, so no expert leaves the card"),
        prompt_stream: na("a dense trunk: no routed experts, so no expert leaves the card"),
        checkpoint: na(ENCODER),
        draft_mtp: na(ENCODER),
        draft_block: na(ENCODER),
        draft_lookup: na(ENCODER),
        parallel: na(ENCODER),
        ctx: at("crates/gpu-gates/src/bin/shared/nemotron_decision_seat.rs", "choose_ctx("),
        ctx_floor: na(ENCODER),
        tools: na(ENCODER),
        images: na("the release reads text alone: its checkpoint holds no image encoder"),
        prompt_cache: na(ENCODER),
        slot_file: na(ENCODER),
        cache_file: na(ENCODER),
        kv_share: na(ENCODER),
        draft_sampled: na(ENCODER),
        giveback: na(ENCODER),
        cut: na(ENCODER),
    }),
    row!(Raon1Body, Cuda, "--model raon1", ["Raon-1-mini-preview"], [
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
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs", "choose_ctx("),
        ctx_floor: na("whole on the card: its plan keeps nothing on the host tier"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs", "ChatSurface::read("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: missing(STUB_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/raon1.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/raon1/mod.rs", "cut_checkpointed("),
    }),
    row!(KimiK3Body, Cuda, "--model kimik3", ["Kimi K3.1 Pro", "Kimi K3"], [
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
        parallel: at("crates/app/src/arch/kimi_k3/mod.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu/src/arch/kimi_k3/body.rs", "fit_rooms("),
        tools: at("crates/model/src/arch/kimi_k3/spec.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: missing(HYBRID_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: at("crates/gpu-gates/src/bin/shared/serve_seats/kimi_k3.rs", "set_kv_giveback(mode)"),
        cut: at("crates/app/src/arch/kimi_k3/mod.rs", "cut_checkpointed("),
    }),
    row!(MuseSparkBody, Cuda, "--model musespark", ["Muse Spark Open 816B-A42B"], [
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
        checkpoint: na("every layer's store is a plane of positions, the sliding layers too (the head-64 flash has no ring entry): a prefix is its K/V rows"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: missing("no DSpark/DFlash draft is served for this family"),
        draft_lookup: missing("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/musespark.rs", "const RESIDENT: bool = true"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/musespark/spec.rs", "ToolFormat::"),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/musespark.rs", "takes_cache_ram("),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/musespark/mod.rs", "keep_positions("),
    }),
    row!(FlintBody, Cuda, "--model flint", ["K-EXAONE-2.0-750B-A37B", "Flint"], [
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
        prompt_cache: missing(HYBRID_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/flint.rs", "keepable_at("),
    }),
    row!(MistralLarge4Body, Cuda, "--model mistrallarge4", ["Mistral Large 4"], [
        "crates/gpu-mistrallarge4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs",
        "crates/model/src/arch/mistrallarge4/",
        "crates/app/src/arch/mistrallarge4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
        "crates/app/src/arch/mod.rs",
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
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "takes_cache_ram("),
        slot_file: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "fn save_state(&mut self, out: &mut dyn Write)"),
        cache_file: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "fn read_saved("),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/mistrallarge4.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/mod.rs", "keep_positions("),
    }),
    row!(Hy4Body, Cuda, "--model hy4", ["Hy4-Flash", "Hy4.1-Flash"], [
        "crates/gpu-hy4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs",
        "crates/model/src/arch/hy4/",
        "crates/app/src/arch/hy4/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/prompted.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-hy4/src/body.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu-hy4/src/placed.rs", "hosted_hybrid_cols("),
        node: missing("no LegFamily: the tier card and the Spark node do not serve its experts"),
        xstream: at("crates/gpu-hy4/src/batch/pass.rs", "XStreamBody"),
        residency: at("crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-hy4/src/body.rs", "StreamSide"),
        checkpoint: at("crates/gpu-hy4/src/seq.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs", "DraftWord::Dspark"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs", "DraftWord::Lookup"),
        parallel: at("crates/app/src/arch/hy4/mod.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu-hy4/src/rooms.rs", "fit_rooms("),
        tools: at("crates/model/src/arch/hy4/spec.rs", "ToolFormat::"),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs", "const PROJECTORS: &'static [&'static str] = &[vision"),
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "takes_cache_ram("),
        slot_file: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn save_state(&mut self, out: &mut dyn Write)"),
        cache_file: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn read_saved("),
        kv_share: missing(POINTS_NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: at("crates/gpu-gates/src/bin/shared/serve_seats/hy4.rs", "set_kv_giveback(mode)"),
        cut: at("crates/app/src/arch/hy4/mod.rs", "cut_checkpointed("),
    }),
    row!(Ernie55Body, Cuda, "--model ernie55", ["ERNIE 5.5 Flash Preview"], [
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
        parallel: at("crates/app/src/arch/ernie55/mod.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/ernie55/spec.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: missing(HYBRID_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/ernie55/mod.rs", "cut_checkpointed("),
    }),
    row!(GlmLoopBody, Cuda, "--model glmloop", ["GLM-5.4"], [
        "crates/gpu-glmloop/",
        "crates/gpu-gates/src/bin/shared/serve_seats/glmloop.rs",
        "crates/model/src/arch/glm_loop/",
        "crates/app/src/arch/glmloop/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/prompted.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-glmloop/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-glmloop/src/body.rs", "hosted_hybrid_tiered("),
        node: waived("no LegFamily: the tier card and the Spark node do not serve its experts", "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; node is not built"),
        xstream: at("crates/gpu-glmloop/src/stream.rs", "XStreamBody"),
        residency: at("crates/gpu-glmloop/src/body.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-glmloop/src/stream.rs", "StreamFacts"),
        checkpoint: at("crates/gpu-glmloop/src/rings.rs", "Checkpoints"),
        draft_mtp: waived("the file's next-token layer is not run", "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; draft_mtp is not built"),
        draft_block: waived("no DSpark/DFlash draft is served for this family", "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; draft_block is not built"),
        draft_lookup: waived("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)", "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; draft_lookup is not built"),
        parallel: waived("one sequence: the looped layers' rings hold the end of one, so --parallel above 1 is refused by name", "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; parallel is not built"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu-glmloop/src/rooms.rs", "TierRooms for"),
        tools: at("crates/model/src/arch/glm_loop/spec.rs", "chat_of("),
        images: waived("the checkpoint's vision tower is not read", "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; images is not built"),
        prompt_cache: waived(HYBRID_NO_CACHE, "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; prompt_cache is not built"),
        slot_file: waived(NO_SLOT_FILE, "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; slot_file is not built"),
        cache_file: waived(NO_CACHE_FILE, "lead", "2026-12-25", "0.4.16 ships the family on one card with one slot; cache_file is not built"),
        kv_share: na(ONE_SLOT_NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: at("crates/gpu-gates/src/bin/shared/serve_seats/glmloop.rs", "prompted::set_kv_giveback("),
        cut: at("crates/app/src/arch/glmloop/mod.rs", "cut_checkpointed("),
    }),
    row!(Ling33Body, Cuda, "--model ling33", ["Ling 3.3 Flash"], [
        "crates/gpu-ling33/",
        "crates/gpu-gates/src/bin/shared/serve_seats/ling33.rs",
        "crates/model/src/arch/ling33/",
        "crates/app/src/arch/ling33/",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/prompted.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/spark_draft.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-ling33/src/body.rs", "HostResidency"),
        nvme: at("crates/gpu-ling33/src/body.rs", "hosted_hybrid_cols("),
        node: waived("no LegFamily: the tier card and the Spark node do not serve its experts", "lead", "2026-12-26", "0.4.17 ships the family on one card and system memory; the Spark leg is planned next"),
        xstream: at("crates/gpu-ling33/src/bulk.rs", "XStreamBody"),
        residency: at("crates/gpu-ling33/src/body.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-ling33/src/bulk.rs", "StreamFacts"),
        checkpoint: at("crates/gpu-ling33/src/seq.rs", "Checkpoints"),
        draft_mtp: na("the file carries no next-token layer"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/ling33.rs", "DraftWord::Dspark"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/ling33.rs", "DraftWord::Lookup"),
        parallel: at("crates/app/src/arch/ling33/mod.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu-ling33/src/rooms.rs", "TierRooms for"),
        tools: at("crates/model/src/arch/ling33/spec.rs", "chat_of("),
        images: waived("the checkpoint's vision tower is not read", "lead", "2026-12-26", "0.4.17 serves text; an image is refused by name and the vision tower is planned next"),
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "takes_cache_ram("),
        slot_file: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn save_state(&mut self, out: &mut dyn Write)"),
        cache_file: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn read_saved("),
        kv_share: waived(NO_SHARE, "lead", "2026-12-26", "0.4.17 steps up to four slots together; each slot reads its own prompt"),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/spark_draft.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: at("crates/gpu-gates/src/bin/shared/serve_seats/ling33.rs", "prompted::set_kv_giveback("),
        cut: at("crates/app/src/arch/ling33/mod.rs", "cut_checkpointed("),
    }),
    row!(Mistral5Body, Cuda, "--model mistral5", ["NemoChonk-Flash 422B", "Mistral 5 Nano", "Mistral 5 Flash"], [
        "crates/gpu-mistral5/",
        "crates/gpu-gates/src/bin/shared/serve_seats/mistral5.rs",
        "crates/model/src/arch/mistral5/",
        "crates/app/src/arch/mistral5.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: at("crates/gpu-mistral5/src/seat.rs", "Hybrid<HostRun>"),
        nvme: at("crates/gpu-mistral5/src/placed.rs", "hosted_hybrid_cols("),
        node: waived("no LegFamily: the tier card and the Spark node do not serve its experts", "lead", "2026-12-19", "0.4.9 ships the family on one card with host experts; the Spark leg (a LegFamily for the MXFP4 experts) is its next step"),
        xstream: at("crates/gpu-mistral5/src/stream.rs", "XMode"),
        residency: at("crates/gpu-gates/src/bin/shared/serve_seats/mistral5.rs", "residency: Residency"),
        prompt_stream: at("crates/gpu-mistral5/src/body.rs", "StreamSide"),
        checkpoint: at("crates/gpu-mistral5/src/body.rs", "Checkpoints"),
        draft_mtp: at("crates/gpu-gates/src/bin/shared/serve_seats/mistral5.rs", "const MTP: bool = true"),
        draft_block: na("no DSpark/DFlash draft model is published for this family"),
        draft_lookup: waived("the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)", "lead", "2026-12-19", "the MTP draft (2 drafts a window) is the family's draft in 0.4.9; lookup beside it is not built"),
        parallel: at("crates/app/src/arch/mistral5.rs", "type Sequences = ResidentSequences"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: waived("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)", "lead", "2026-12-19", "the DSA stores take every K/V byte at the context's cap (676 B a position a block, small beside the experts); rooms are not built"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "ChatSurface::read("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/mistral5.rs", "const PROJECTORS: &'static [&'static str] = &[vision"),
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "takes_cache_ram("),
        slot_file: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn save_state(&mut self, out: &mut dyn Write)"),
        cache_file: at("crates/gpu-gates/src/bin/shared/serve_seats/hybrid.rs", "fn read_saved("),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/mistral5.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: na(NO_ROOMS),
        cut: at("crates/app/src/arch/mistral5.rs", "cut_checkpointed("),
    }),
    row!(Inkling2Body, Cuda, "--model inkling2", ["Inkling 2 Small", "Inkling 2 Mini"], [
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
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "AutoSlots"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "choose_ctx("),
        ctx_floor: at("crates/gpu/src/arch/inkling2/rooms.rs", "fit_rooms("),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "ChatSurface::read("),
        images: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "vision_seat::"),
        prompt_cache: missing(STUB_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: at("crates/gpu-gates/src/bin/shared/serve_seats/inkling2.rs", "set_kv_giveback(KvGiveback::Reset)"),
        cut: at("crates/app/src/arch/inkling2.rs", "cut_checkpointed("),
    }),
    row!(ErgoBody, Cuda, "--model ergo", ["Amazon Ergo"], [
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
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/ergo.rs", "const RESIDENT: bool = true"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: missing("no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)"),
        tools: at("crates/model/src/arch/ergo/spec.rs", "chat_of("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: missing(STUB_NO_CACHE),
        slot_file: missing(NO_SLOT_FILE),
        cache_file: missing(NO_CACHE_FILE),
        kv_share: missing(NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na(NO_ROOMS),
        cut: at("crates/gpu-ergo/src/body.rs", "cut_keeps("),
    }),
    // Muse Glimmer 1.5: a dense trunk whole on one card, or for a GGUF file with its first layers on the host, served
    // by `--model glimmer` (a GGUF file or the NVFP4 checkpoint folder), one sequence, the prompt the body's pass, with lookup and DFlash2 block drafting.
    row!(GlimmerBody, Cuda, "--model glimmer", ["Muse Glimmer 1.5 30B"], [
        "crates/gpu-glimmer/",
        "crates/gpu-gates/src/bin/shared/serve_seats/glimmer.rs",
        "crates/model/src/arch/glimmer/",
        "crates/model/src/arch/muse.rs",
        "crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs",
    ], {
        host: waived("a GGUF file too large for the card runs its first layers on the host (--host-layers), by this family's own walk and not the expert host tier; the NVFP4 checkpoint folder needs a dense AVX2 NVFP4 walk", "lead", "2026-12-20", "CPU tiering for dense NVFP4 is not built"),
        nvme: waived("not planned: a CPU or NVMe tier for dense layers needs a dense AVX2 NVFP4 walk, and the 15.7 GB of text weights fit one 32 GB card", "lead", "2026-12-20", "0.4.10 ships the 30B dense trunk whole on one 32 GB+ card; NVMe tiering for dense NVFP4 is not built"),
        node: waived("not planned: a CPU or NVMe tier for dense layers needs a dense AVX2 NVFP4 walk, and the 15.7 GB of text weights fit one 32 GB card", "lead", "2026-12-20", "0.4.10 ships the 30B dense trunk whole on one 32 GB+ card; multi-node tiering is not built"),
        xstream: waived("a prompt's units run a GGUF file's host layers on the card through one layer's room, by this family's own walk and not the expert stream; a decode step streams no layer", "lead", "2026-12-20", "dense layer streaming for smaller cards comes after 0.4.10"),
        residency: na("a dense trunk: every layer is resident and there are no experts to swap"),
        prompt_stream: na("a dense trunk: there are no host experts to move onto the card during a prompt call"),
        checkpoint: waived("sliding-window layers: only the live sequence is cut back (cut_keeps), no checkpoint and no prompt cache", "lead", "2026-12-20", "0.4.10 cuts back within the sliding-window rings' reach; checkpoints come after the release"),
        draft_mtp: na("the file carries no next-token layer (the reader's mtp is empty)"),
        draft_block: at("crates/gpu-gates/src/bin/shared/serve_seats/glimmer.rs", "Draft::Dspark"),
        draft_lookup: at("crates/gpu-gates/src/bin/shared/serve_seats/glimmer.rs", "const DRAFTS: bool = true;"),
        parallel: at("crates/gpu-gates/src/bin/shared/serve_seats/glimmer.rs", "const RESIDENT: bool = true;"),
        ctx: at("crates/gpu-gates/src/bin/shared/serve_seats/tiered.rs", "choose_ctx("),
        ctx_floor: waived("planned G7: the K/V planes grow past a floor (f16 or Q8_0 planes)", "lead", "2026-12-20", "0.4.10 sizes f16 K/V planes to the card budget up front; K/V floor and Q8_0 rooms come after"),
        tools: at("crates/model/src/arch/glimmer/spec.rs", "ToolFormat::"),
        images: waived("planned G9: the vision tower and projector (no encoder reads this checkpoint yet)", "lead", "2026-12-20", "0.4.10 ships the text trunk and DFlash2 drafter; the vision encoder comes after"),
        prompt_cache: at("crates/gpu-gates/src/bin/shared/serve_seats/glimmer.rs", "takes_cache_ram("),
        slot_file: waived(NO_SLOT_FILE, "lead", "2026-12-20", "0.4.10 ships without slot save/restore for Glimmer"),
        cache_file: waived(NO_CACHE_FILE, "lead", "2026-12-20", "0.4.10 ships without cache file persistence for Glimmer"),
        kv_share: missing(NO_SHARE),
        draft_sampled: at("crates/gpu-gates/src/bin/shared/serve_seats/glimmer.rs", "fn drafts_sampled(&self) -> bool"),
        giveback: na(NO_ROOMS),
        cut: at("crates/gpu-glimmer/src/body.rs", "cut_keeps("),
    }),
    row!(Host, Cpu, "--model host", ["DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone)"], [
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
        parallel: missing("the host target holds one sequence (host_seat.rs); --parallel above 1 is refused by name"),
        ctx: na("the host cache grows as positions are fed: no context is fitted, the trained context bounds it"),
        ctx_floor: na("no card: the host engine runs the whole model"),
        tools: at("crates/gpu-gates/src/bin/shared/serve_seats/host_seat.rs", "ChatSurface::read("),
        images: na("no vision tower in crates/vision/src/arch reads this family's checkpoint"),
        prompt_cache: missing("the host seat runs no prompt cache: its snapshot is a refusal stub (NO_CACHE) and --cache-ram is refused by name"),
        slot_file: missing("the host seat takes no --slot-save-path: the start refuses it by name (it runs no prompt cache)"),
        cache_file: missing("the host seat takes no --slot-save-path: the start refuses it by name (it runs no prompt cache)"),
        kv_share: na(ONE_SLOT_NO_SHARE),
        draft_sampled: na(NO_DRAFT),
        giveback: na("no card: the host engine holds no K/V room to give back"),
        cut: at("crates/model/src/arch/deepseek2/target.rs", "n.min(self.pos())"),
    }),
    row!(Qwen35Body, Metal, "bloomery-serve-metal", ["Qwen3.8-27B", "Ornith-1.5-35B-A3B", "MiniCPM-V 4.7 35B-A3B", "Sage-A1.5", "Qwen3.6-35B-A3B", "Qwen3-Coder-30B-A3B-Instruct", "Qwen3-30B-A3B-Instruct-2507", "LFM3-1.7B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen2.5-Coder-7B-Instruct", "Kestrel-4B-Coder"], [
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
        parallel: at("crates/metal/src/bin/bloomery_serve_metal.rs", "SwapEngine::new("),
        ctx: missing("unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes"),
        ctx_floor: na("one pool of unified memory: every weight is resident, there is no host tier"),
        tools: at("crates/metal/src/bin/bloomery_serve_metal.rs", "ChatSurface::read("),
        images: missing("--mmproj takes qwen4exp and inkling2 files only (metal/src/arch/mod.rs DEFAULT image: false)"),
        prompt_cache: at("crates/metal/src/arch/qwen3moe/target.rs", "fn seq_bytes_mut(&mut self) -> Option<&mut dyn runtime::seqbytes::SeqBytes>"),
        slot_file: at("crates/metal/src/arch/qwen3moe/target.rs", "fn seq_bytes(&self) -> Option<&dyn runtime::seqbytes::SeqBytes>"),
        cache_file: at("crates/metal/src/arch/qwen3moe/target.rs", "fn seq_bytes(&self) -> Option<&dyn runtime::seqbytes::SeqBytes>"),
        kv_share: missing(NO_SHARE_METAL),
        draft_sampled: missing("a request that samples reads the logits row, which leaves the draft off until the next reset (bloomery_serve_metal.rs)"),
        giveback: na(NO_ROOMS_UNIFIED),
        cut: at("crates/metal/src/arch/qwen3moe/target.rs", "fn keepable("),
    }),
    row!(Qwen38Body, Metal, "bloomery-serve-metal", ["Qwen4-35B-A3B"], [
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
        draft_mtp: at("crates/metal/src/arch/qwen4exp/mtp.rs", "MtpDraft::new("),
        draft_block: missing("no block draft on Metal"),
        draft_lookup: at("crates/metal/src/arch/qwen4exp/generate.rs", "Lookup::new()"),
        parallel: at("crates/metal/src/bin/bloomery_serve_metal.rs", "SwapEngine::new("),
        ctx: missing("unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes"),
        ctx_floor: na("one pool of unified memory: every weight is resident, there is no host tier"),
        tools: at("crates/metal/src/bin/bloomery_serve_metal.rs", "ChatSurface::read("),
        images: at("crates/metal/src/arch/mod.rs", "image: true"),
        prompt_cache: at("crates/metal/src/arch/qwen4exp/target.rs", "fn seq_bytes_mut(&mut self) -> Option<&mut dyn runtime::seqbytes::SeqBytes>"),
        slot_file: at("crates/metal/src/arch/qwen4exp/target.rs", "fn seq_bytes(&self) -> Option<&dyn runtime::seqbytes::SeqBytes>"),
        cache_file: at("crates/metal/src/arch/qwen4exp/target.rs", "fn seq_bytes(&self) -> Option<&dyn runtime::seqbytes::SeqBytes>"),
        kv_share: missing(NO_SHARE_METAL),
        draft_sampled: missing("a request that samples reads the logits row, which leaves the draft off until the next reset (bloomery_serve_metal.rs)"),
        giveback: na(NO_ROOMS_UNIFIED),
        cut: at("crates/metal/src/arch/qwen4exp/session.rs", "fn keepable("),
    }),
    row!(Inkling2Body, Metal, "bloomery-serve-metal", ["Inkling 2 Mini"], [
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
        draft_lookup: at("crates/metal/src/bin/bloomery_serve_metal.rs", "Lookup::new"),
        parallel: at("crates/metal/src/bin/bloomery_serve_metal.rs", "SwapEngine::new("),
        ctx: missing("unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes"),
        ctx_floor: na("one pool of unified memory: every weight is resident, there is no host tier"),
        tools: at("crates/metal/src/bin/bloomery_serve_metal.rs", "ChatSurface::read("),
        images: at("crates/metal/src/arch/inkling2/target.rs", "impl PromptMedia for Session"),
        prompt_cache: at("crates/metal/src/arch/inkling2/target.rs", "fn seq_bytes_mut(&mut self) -> Option<&mut dyn runtime::seqbytes::SeqBytes>"),
        slot_file: at("crates/metal/src/arch/inkling2/target.rs", "fn seq_bytes(&self) -> Option<&dyn runtime::seqbytes::SeqBytes>"),
        cache_file: at("crates/metal/src/arch/inkling2/target.rs", "fn seq_bytes(&self) -> Option<&dyn runtime::seqbytes::SeqBytes>"),
        kv_share: missing(NO_SHARE_METAL),
        draft_sampled: missing("a request that samples reads the logits row, which leaves the draft off until the next reset (bloomery_serve_metal.rs)"),
        giveback: na(NO_ROOMS_UNIFIED),
        cut: at("crates/metal/src/arch/inkling2/session.rs", "fn keepable("),
    }),
];

/// A model of a row whose attached cell does not hold for it (the owner's code is the family's; the model's
/// file is one it refuses), with the fact. `tools/support.py check` and a test hold it to the row's names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Except {
    pub program: Program,
    pub backend: Backend,
    pub owner: Owner,
    /// Names from the row's [`Row::names`], as spelt there.
    pub models: &'static [&'static str],
    pub fact: &'static str,
}

/// The exceptions.
pub const EXCEPTS: &[Except] = &[Except {
    program: Program::Qwen35Body,
    backend: Backend::Metal,
    owner: Owner::DraftLookup,
    models: &["Qwen2.5-Coder-7B-Instruct", "LFM3-1.7B"],
    fact: "`--draft lookup` is refused at open by name: the verify pass does not serve the file \
           (Session::verify_serves in bloomery_serve_metal.rs open_lookup; Qwen2.5-Coder's biased \
           projections have no M-row mat-vec, LFM3's sandwich residual no M-row join)",
}];

/// The header lines of [`tsv`].
const TSV_HEAD: &str = "# The support table (bloomery_placement::support): what each served family attaches of the \
common owners, per backend.\n# Generated: SUPPORT_BLESS=1 cargo test -p bloomery-placement support rewrites it; \
tools/support.py check holds it to the code, tools/support.py release to the last tag's.\n\
# owner<TAB>key<TAB>stale(0|1)<TAB>witness<TAB>what\n\
# row<TAB>family<TAB>backend<TAB>paths (space-separated; a directory ends /)\n\
# name<TAB>family<TAB>backend<TAB>start<TAB>model<TAB>model...: what starts the row's family, and the models it serves, newest first\n\
# cell<TAB>family<TAB>backend<TAB>owner<TAB>state<TAB>a<TAB>b: attached a=file b=needle; na a=fact; \
missing a=note; waived a=note b=who|date|reason\n\
# except<TAB>family<TAB>backend<TAB>owner<TAB>fact<TAB>model<TAB>model...: models of an attached cell's row it does not hold for\n";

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
        out.push_str(&format!(
            "name\t{}\t{}\t{}\t{}\n",
            r.family(),
            r.backend.word(),
            r.start,
            r.names.join("\t")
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
    for e in EXCEPTS {
        out.push_str(&format!(
            "except\t{}\t{}\t{}\t{}\t{}\n",
            e.program.name(),
            e.backend.word(),
            e.owner.key(),
            e.fact,
            e.models.join("\t")
        ));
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
    "ctx", "floor", "tools", "image", "pcache", "slotf", "cachef", "share", "dsamp", "givbk",
    "cut",
];

/// The table for a reader: a line a row (`yes` attached, `-` not applicable, `MISSING`, `waived`),
/// then what starts each row and the models it serves, every missing cell with its note, and what each
/// column is.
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
    out.push_str("\nmodels (what starts the row, then what it serves, newest first):\n");
    for r in ROWS {
        out.push_str(&format!(
            "  {} {}: {} -- {}\n",
            r.family(),
            r.backend.word(),
            r.start,
            r.names.join(", ")
        ));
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
    out.push_str("\nexceptions (a model of an attached cell's row it does not hold for):\n");
    for e in EXCEPTS {
        out.push_str(&format!(
            "  {} {} {}: {} -- {}\n",
            e.program.name(),
            e.backend.word(),
            e.owner.key(),
            e.models.join(", "),
            e.fact
        ));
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
            let names: Vec<String> = r.names.iter().map(|n| quoted(n)).collect();
            format!(
                "{{\"family\":{},\"backend\":{},\"start\":{},\"names\":[{}],\"cells\":{{{}}}}}",
                quoted(r.family()),
                quoted(r.backend.word()),
                quoted(r.start),
                names.join(","),
                cells.join(",")
            )
        })
        .collect();
    let excepts: Vec<String> = EXCEPTS
        .iter()
        .map(|e| {
            let models: Vec<String> = e.models.iter().map(|m| quoted(m)).collect();
            format!(
                "{{\"family\":{},\"backend\":{},\"owner\":{},\"models\":[{}],\"fact\":{}}}",
                quoted(e.program.name()),
                quoted(e.backend.word()),
                quoted(e.owner.key()),
                models.join(","),
                quoted(e.fact)
            )
        })
        .collect();
    format!(
        "{{\"owners\":[{}],\"rows\":[{}],\"exceptions\":[{}]}}",
        owners.join(","),
        rows.join(","),
        excepts.join(",")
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

    /// Every exception names a row, models that row serves and a cell it attaches (the same rule
    /// `tools/support.py check` holds the committed table to, with its own FAIL-first).
    #[test]
    fn an_exception_names_models_of_its_row_and_an_attached_cell() {
        for e in EXCEPTS {
            let row = ROWS
                .iter()
                .find(|r| r.program == e.program && r.backend == e.backend);
            let row = row.expect("an exception names a row");
            assert!(
                row.cell(e.owner).is_attached(),
                "{}: only an attached cell has exceptions",
                e.owner.key()
            );
            assert!(
                !e.fact.is_empty() && !e.fact.contains(['\t', '\n']),
                "a one-line fact"
            );
            for m in e.models {
                assert!(
                    row.names.contains(m),
                    "{m} is no model of {} {}",
                    row.family(),
                    row.backend.word()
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

    /// The dependency rules over every row ([`Row::follow_rule`]). FAIL-first: the give-back of a
    /// row with a K/V floor written not applicable, and a draft written beside a row with none.
    #[test]
    fn a_cell_that_stands_on_another_says_so() {
        for r in ROWS {
            r.follow_rule().unwrap();
        }
        let mut ink = *ROWS
            .iter()
            .find(|r| r.program == Program::Inkling2Body && r.backend == Backend::Cuda)
            .unwrap();
        assert!(ink.cell(Owner::CtxFloor).is_attached());
        ink.cells[Owner::Giveback as usize] = na("no rooms");
        let e = ink.follow_rule().unwrap_err();
        assert!(e.contains("inkling2 cuda giveback"), "{e}");
        let mut host = *ROWS.iter().find(|r| r.backend == Backend::Cpu).unwrap();
        assert!(!host.cell(Owner::Parallel).is_attached());
        host.cells[Owner::KvShare as usize] = missing("a second slot");
        let e = host.follow_rule().unwrap_err();
        assert!(e.contains("host cpu kv_share"), "{e}");
        let mut flint = *ROWS
            .iter()
            .find(|r| r.program == Program::FlintBody)
            .unwrap();
        flint.cells[Owner::DraftSampled as usize] = na("no draft");
        let e = flint.follow_rule().unwrap_err();
        assert!(e.contains("flint cuda draft_sampled"), "{e}");
    }

    /// The owner words a refusal's text names: the word after `docs/support.tsv: ` and the second
    /// argument of an `unowned(` call, which is how `CachePolicy::refuse` names its owner.
    fn owners_named(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let word = |rest: &str| -> String {
            rest.chars()
                .take_while(|c| c.is_ascii_lowercase() || *c == '_')
                .collect()
        };
        for (at, _) in text.match_indices("docs/support.tsv: ") {
            let w = word(&text[at + "docs/support.tsv: ".len()..]);
            if !w.is_empty() {
                out.push(w);
            }
        }
        for (at, _) in text.match_indices("unowned(") {
            let rest = &text[at + "unowned(".len()..];
            let Some(comma) = rest.find(',') else {
                continue;
            };
            if let Some(quoted) = rest[comma + 1..].trim_start().strip_prefix('"') {
                let w = word(quoted);
                if !w.is_empty() && quoted[w.len()..].starts_with('"') {
                    out.push(w);
                }
            }
        }
        out
    }

    /// Every `.rs` file under `dir`, read.
    fn sources(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        for entry in std::fs::read_dir(dir).expect("a source directory") {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                sources(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs")
                && let Ok(text) = std::fs::read_to_string(&path)
            {
                out.push((path.display().to_string(), text));
            }
        }
    }

    /// Every owner a refusal prints is a row of this table: the cache flags' refusal
    /// (`serve::cachepolicy`), the `--kv-floor` one (`llama_place`), the seats' and Metal's all
    /// quote `(docs/support.tsv: <owner> <state>)`, so a message that names an owner the table has
    /// no column for cites a cell nobody can read. FAIL-first: the walk over a text naming
    /// `prompt_cach` finds the word and the table does not hold it.
    #[test]
    fn every_owner_a_refusal_names_is_a_column() {
        let keys: Vec<&str> = Owner::ALL.iter().map(|o| o.key()).collect();
        let bad = owners_named(
            "unowned(CACHE_RAM, \"prompt_cach\", x) and (docs/support.tsv: prompt_cache missing)",
        );
        assert_eq!(bad, ["prompt_cache", "prompt_cach"]);
        assert!(!keys.contains(&"prompt_cach"));
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut files = Vec::new();
        for dir in ["serve", "gpu-gates", "metal", "placement"] {
            sources(&root.join(dir).join("src"), &mut files);
        }
        let mut seen = 0;
        let mut wrong = Vec::new();
        for (path, text) in &files {
            for owner in owners_named(text) {
                seen += 1;
                if !keys.contains(&owner.as_str()) && !path.ends_with("placement/src/support.rs") {
                    wrong.push(format!(
                        "{path}: a refusal names {owner:?}, no owner of the table"
                    ));
                }
            }
        }
        assert!(
            seen >= 8,
            "the refusal sites were not found: {seen} owner words in {} files",
            files.len()
        );
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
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
        for r in ROWS {
            let line = format!(
                "  {} {}: {} -- {}",
                r.family(),
                r.backend.word(),
                r.start,
                r.names.join(", ")
            );
            assert!(t.lines().any(|l| l == line), "{line}\n{t}");
            assert!(
                j.contains(&format!(
                    "\"start\":\"{}\",\"names\":[{}]",
                    r.start,
                    r.names
                        .iter()
                        .map(|n| format!("\"{n}\""))
                        .collect::<Vec<_>>()
                        .join(",")
                )),
                "{j}"
            );
        }
        for e in EXCEPTS {
            let who = format!(
                "{} {} {}: {}",
                e.program.name(),
                e.backend.word(),
                e.owner.key(),
                e.models.join(", ")
            );
            assert!(
                t.lines().any(|l| l.starts_with(&format!("  {who} -- "))),
                "{t}"
            );
            let models: Vec<String> = e.models.iter().map(|m| format!("\"{m}\"")).collect();
            assert!(
                j.contains(&format!(
                    "\"owner\":\"{}\",\"models\":[{}]",
                    e.owner.key(),
                    models.join(",")
                )),
                "{j}"
            );
        }
        let w = waived("n", "lead", "2026-12-07", "r");
        assert_eq!(w.state(), "waived");
    }

    /// A name as a doc spells it, reduced to its lower-case letters and digits.
    fn norm(s: &str) -> String {
        s.chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect()
    }

    /// Whether the model a doc calls `doc` is the model a row calls `row_name`: the same letters
    /// and digits (`qwen3.6-35b-a3b` is `Qwen3.6-35B-A3B`), or the doc's shorter name is the start
    /// of the row's up to a variant (`Qwen3-30B-A3B` and `Qwen3-30B-A3B-Instruct-2507`) or a
    /// parenthesis. `MiniMax-M3` is not `MiniMax-M3.1-Flash`.
    fn same_model(doc: &str, row_name: &str) -> bool {
        let (d, r) = (doc.trim().to_lowercase(), row_name.trim().to_lowercase());
        norm(&d) == norm(&r)
            || r.strip_prefix(&d).is_some_and(|rest| {
                rest.starts_with(" (")
                    || rest
                        .strip_prefix('-')
                        .is_some_and(|x| x.starts_with(char::is_alphabetic))
            })
    }

    /// `text` as plain words: a link keeps its text and loses its target, a parenthesis and what
    /// it holds go.
    fn plain(text: &str) -> String {
        let cs: Vec<char> = text.chars().collect();
        let (mut out, mut depth, mut i) = (String::new(), 0u32, 0);
        while i < cs.len() {
            match cs[i] {
                ']' if depth == 0 && cs.get(i + 1) == Some(&'(') => {
                    while i < cs.len() && cs[i] != ')' {
                        i += 1;
                    }
                }
                '[' | ']' => {}
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                c if depth == 0 => out.push(c),
                _ => {}
            }
            i += 1;
        }
        out.trim().to_owned()
    }

    /// A repo file's text.
    fn repo_file(rel: &str) -> String {
        let path = format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// The rows a `--model` word starts on a card backend.
    fn rows_of_seat(seat: &str) -> Vec<&'static Row> {
        let start = format!("--model {seat}");
        ROWS.iter()
            .filter(|r| r.backend != Backend::Metal && r.start == start)
            .collect()
    }

    /// The README's supported-models table (`| Category | Model families |`): each bold model name
    /// listed in its second column (split on `/`).
    fn readme_models() -> Vec<String> {
        let (mut out, mut inside) = (Vec::new(), false);
        for line in repo_file("README.md").lines() {
            if line.starts_with("| Category | Model families |") {
                inside = true;
            } else if !line.starts_with('|') {
                inside = false;
            } else if inside && !line.starts_with("|---") {
                let cell = plain(line.split('|').nth(2).unwrap_or_default());
                let mut rest = cell.as_str();
                while let Some((_, after_open)) = rest.split_once("**") {
                    let Some((bold, tail)) = after_open.split_once("**") else {
                        break;
                    };
                    for model in bold.split('/').map(str::trim) {
                        if !model.is_empty() {
                            out.push(model.to_owned());
                        }
                    }
                    rest = tail;
                }
            }
        }
        out
    }

    /// The models `docs/models.md` and `README.md` name that the decide seat serves (the decide
    /// seat runs one head over a trunk another seat's program also runs, so it has no row of its
    /// own).
    const DECISION_MODELS: [&str; 2] = ["Clef-Flash", "lev"];

    /// What a README "Model family" cell holds that is a dialect class rather than one verified
    /// model row.
    const NOT_MODELS: [&str; 1] = ["Standard GGUF dialects"];

    /// Every row names its models and what starts them, and no model has two rows on a backend.
    #[test]
    fn every_row_names_its_models() {
        let mut seen: Vec<(Backend, String, &str)> = Vec::new();
        for r in ROWS {
            let who = format!("{} {}", r.family(), r.backend.word());
            assert!(
                r.start.starts_with("--model ")
                    || r.start == "--embd-model"
                    || (r.backend == Backend::Metal && r.start == "bloomery-serve-metal"),
                "{who}: start {:?} is no way to start a family",
                r.start
            );
            assert!(!r.names.is_empty(), "{who}: no model is named");
            for n in r.names {
                assert!(
                    !n.is_empty() && *n == n.trim() && !n.contains(['\t', '\n']),
                    "{who}: the name {n:?} is empty or carries a tab or an edge space"
                );
                if let Some((_, other, _)) = seen
                    .iter()
                    .find(|(b, o, _)| *b == r.backend && norm(o) == norm(n))
                {
                    panic!("{who}: {other} is named on this backend twice");
                }
                seen.push((r.backend, (*n).to_owned(), r.family()));
            }
        }
    }

    /// A model the docs name has a row: every model of the README's supported-models table and of
    /// `docs/models.md`'s table is named by some row; every row of `tools/catalog.tsv` (the map
    /// `--model NAME` reads) by a row of its seat; every name of the Mac server's rows
    /// (`crates/metal/src/agent/rows.rs`) by a Metal row. The decide models ([`DECISION_MODELS`])
    /// are the one exception. FAIL-first: a name taken out of a row, or a model added to a doc, is
    /// this test's red naming the doc and the model.
    #[test]
    fn every_model_the_docs_name_has_a_row() {
        let mut bad: Vec<String> = Vec::new();
        let named = |rows: &[&Row], model: &str| {
            rows.iter()
                .any(|r| r.names.iter().any(|n| same_model(model, n)))
        };
        let all: Vec<&Row> = ROWS.iter().collect();
        // The README's supported-models table.
        let readme = readme_models();
        assert!(
            readme.len() >= 15,
            "the README's supported-models table was not read: {readme:?}"
        );
        for model in &readme {
            if DECISION_MODELS.contains(&model.as_str()) || NOT_MODELS.contains(&model.as_str()) {
                continue;
            }
            if !named(&all, model) {
                bad.push(format!("README.md: {model} is named by no row"));
            }
        }
        // docs/models.md: the first table, under "## Models".
        let (mut inside, mut listed) = (false, 0);
        for line in repo_file("docs/models.md").lines() {
            if line.starts_with("## ") {
                inside = line == "## Models";
            } else if inside && line.starts_with("| ") && !line.starts_with("| Model ") {
                let model = plain(line.split('|').nth(1).unwrap_or_default());
                listed += 1;
                if !DECISION_MODELS.contains(&model.as_str()) && !named(&all, &model) {
                    bad.push(format!("docs/models.md: {model} is named by no row"));
                }
            }
        }
        assert!(
            listed >= 20,
            "docs/models.md's table was not read: {listed} rows"
        );
        // tools/catalog.tsv: name, aliases, seat.
        let mut catalog = 0;
        for line in repo_file("tools/catalog.tsv").lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if line.starts_with('#') || f.len() < 3 || f[0] == "name" {
                continue;
            }
            catalog += 1;
            if !named(&rows_of_seat(f[2]), f[0]) {
                bad.push(format!(
                    "tools/catalog.tsv: {} (seat {}) is named by no row of --model {}",
                    f[0], f[2], f[2]
                ));
            }
        }
        assert!(
            catalog >= 25,
            "tools/catalog.tsv was not read: {catalog} rows"
        );
        // The Mac server's rows.
        let metal: Vec<&Row> = ROWS
            .iter()
            .filter(|r| r.backend == Backend::Metal)
            .collect();
        let mut mac = 0;
        for line in repo_file("crates/metal/src/agent/rows.rs").lines() {
            if let Some(name) = line
                .trim()
                .strip_prefix("name: \"")
                .and_then(|r| r.split('"').next())
            {
                mac += 1;
                if !named(&metal, name) {
                    bad.push(format!(
                        "crates/metal/src/agent/rows.rs: {name} is named by no Metal row"
                    ));
                }
            }
        }
        assert!(mac >= 9, "the Mac server's rows were not read: {mac}");
        assert!(
            bad.is_empty(),
            "a model the docs name has no row:\n{}",
            bad.join("\n")
        );
    }
}
