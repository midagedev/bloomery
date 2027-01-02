//! A qwen4exp file planned onto a machine: the one path from the file's
//! headers to a plan that keeps its invariants, as `glm5next::place` is for
//! GLM-5.3-Flash. The hyperparameters, every tensor's role, the typed
//! description and each layer's recurrent and cache bytes ([`KvLayout`]) are
//! read once ([`PlanInputs::read`]); a file with a feature the engine does not
//! run is refused there by the coverage check; then the placement puts every
//! tensor but the routed stacks where its role says — the trunk, the
//! hyper-connections, the PLE site's projections, the router, the shared
//! expert and the head on the card, the PLE table where the host's room says
//! ([`placement::row_table_tier`]: on the host in its file bytes when the
//! room holds it, else on the NVMe tier with its row-read room charged to
//! the host), its rows gathered by the host — and the routed
//! experts where [`Experts`] says: every one on the host
//! ([`PlanInputs::plan`], the plan the program loads), or by the expert rule
//! ([`PlanInputs::plan_with`] under [`Experts::Card`]): each eligible layer's
//! id prefix `[0, n_l)`, spread evenly, on the layers whose three routed stacks the card experts read
//! in their parts ([`routed_rule`] of [`PROGRAM`]: a Q4_K, Q5_K, IQ3_XXS or
//! IQ4_XS gate and up of one type, a Q5_1, Q8_0 or IQ4_NL down, each in the
//! file's blocks), the rest on the host. The same routed rule names every
//! stack whose kernel contract keeps its layer on the host
//! ([`placement::RoutedRule::host_only`]).
//!
//! The attention layers select their positions by the mean-pool indexer at
//! every position the program runs, so no count of positions is refused for
//! the attention's sake; the one bound is the kernels' position argument
//! ([`KERNEL_POSITIONS`]). A card that cannot hold the cache at a context is
//! the plan's own violation ([`Violation::CardOver`]).
//!
//! A plan with an MTP draft ([`PlanInputs::plan_mtp`]) is that plan, bit for
//! bit, beside the draft layer's own plan ([`MtpInputs`]): its file's tensors
//! as the card holds them ([`mtp_tensors`]), its routed experts every one on
//! the card and its dense store, counted in the draft's own heap, and the
//! head's row map; the target card's bound is checked on the sum. The draft
//! borrows the target's `token_embd` and `output`, which the target's plan
//! already holds on the card, so they add nothing: a reduced head reads its
//! rows of `output` in place, and its map is planned at one word a
//! vocabulary id whatever the head, so a plan with a row list is the plan
//! with the full head, byte for byte. Under
//! [`Experts::Card`] ([`PlanInputs::plan_mtp_with`]) the target's expert rule
//! spreads within its card's budget less the draft's card bytes, so the sum
//! fits. The draft program's arena holds a store walk of 64 or 512 rows
//! ([`StoreRows`]), chosen by the plan from its room.

use bloomery_levers::{KvHost, PassWeights};
use bloomery_placement::slots::{self, SeqTerms, Stores, kv_host_room};
use gguf::{GgmlType, Split};
use models::headpick::{HeadRowsError, HeadSet, vocab_sha256};
use models::{
    DeltaKind, DeltaRule, DraftSpec, EngramSpec, Extra, Ffn, HcKind, Mixer, ModelSpec, MtpDraft,
    NgramRule, OutGate, Role, Selector,
};

use super::hparams::Kind;
use super::{mtp, names};
use crate::arch::names::routed_stacks;
use crate::arch::{architecture_is, coverage, place_hybrid};
use crate::placement::accepts::{
    Program, leg_card_format, leg_down_forms, program_of, qwen38_down, qwen38_gate_up, routed_rule,
};
use crate::placement::ctx::{CtxLimit, PastLimit, check_slot_ctx};
use crate::placement::ctx_ask::PlanRefusal;
use crate::placement::graphs::{CaptureRule, GraphNodes};
use crate::placement::heads::{HeadLayout, model_row_heads};
use crate::placement::parts::Parts;
use crate::placement::workstation::{
    self, A6000, CardSpec, GRANULE, HostRead, RTX_3090, SCRATCH, TIER_BATCH_HOST_RESERVE,
    TierBatchBytes, tier_batch_host_bytes, tier_batch_staging_bytes,
};
use crate::placement::{
    self, Card, CardFormat, Device, ExpertList, Format, Host, KvBytes, Machine, ModelTensor,
    ModelTensors, Node, PlacementError, Plan, PlanLevers, RoutedRule, Unimplemented, Violation,
    checked, checked_beside, joined, kernels, kernels::TwinForm,
};
use gguf::digest::hex;

use crate::arch::kv_quant::{KvPair, KvSideFmt};
use runtime::stores::{
    Access, DELTA_VERIFY_ROWS, F16_BYTES, F32_BYTES, PosBuf, PosLayout, delta_carry_bytes,
    delta_lane_bytes, delta_record_bytes, index_ring_bytes, kv_plane_bytes_pair, ple_ring_bytes,
    recurrent_bytes, selecting_rows_bytes_pair,
};
pub use runtime::stores::{PASS_ROWS, conv_ring_rows, ple_ring_rows};

/// The positions the selector's kernels take: the QSA passes take the
/// context as a `u32` launch argument and the selected flash reads `u32`
/// cache rows, so a context past this is one those launches cannot name.
pub const KERNEL_POSITIONS: u64 = u32::MAX as u64;

/// The most positions a load of the file `spec` describes serves: its
/// `ctx_train`, the context it was trained at (the rope runs unscaled;
/// YaRN scaling is not built), within [`KERNEL_POSITIONS`]. `ctx` past it is
/// refused by name ([`check_slot_ctx`]); else the cap. `generate_qwen3moe`
/// and the Qwen3.8 seat take the rule here.
pub fn serve_ctx(ctx: u64, spec: &ModelSpec) -> Result<u64, PlaceError> {
    let bounds = CtxLimit {
        trained: u64::from(spec.ctx_train),
        kernel: Some((KERNEL_POSITIONS, "KERNEL_POSITIONS")),
        verified: None,
    };
    check_slot_ctx(ctx, &bounds).map_err(|p: PastLimit| PlaceError::PastTrained {
        ctx: p.ctx,
        trained: p.trained,
        cap: p.limit,
    })
}

/// Where a plan puts the file's routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    /// Every routed expert on the host: the plan [`PlanInputs::plan`] makes.
    Host,
    /// The expert rule on the layers whose routed stacks [`routed_rule`] of
    /// [`PROGRAM`] loads: each such layer's id prefix `[0, n_l)` on the card, as many as
    /// the card's budget holds, spread evenly over them; the rest on the host.
    Card,
}

/// The Qwen3.8 program, whose card experts read the routed stacks
/// ([`routed_rule`] of it) by part, each in its card format
/// ([`leg_card_format`]: NVFP4 in its planes, every other type as the
/// file stores it): a gate and an up of one type of [`qwen38_gate_up`], and a
/// down of [`qwen38_down`]. A layer with a stack of another type, or of one of
/// these in a part the card leg does not run it in (a Q8_0 gate, an MXFP4
/// down), keeps its experts on the host.
pub const PROGRAM: Program = Program::Qwen38Body;

/// A type [`PROGRAM`]'s card leg reads in some part, in its card format.
/// Coverage reads this type union; the plan and its host-only diagnosis use
/// [`routed_rule`] by part.
#[must_use]
pub fn card_routed(ty: GgmlType) -> Option<CardFormat> {
    (qwen38_gate_up(ty).is_some() || qwen38_down(ty).is_some()).then(|| leg_card_format(ty))
}

/// What a target plan sets aside beside its own terms: `reserve` bytes the
/// expert rule spreads within on each card (kept beside the plan under the
/// all-host rule too, so a unified pool counts it), and the draft `mtp` the
/// load carries, whose saved states the prompt cache's floor counts
/// ([`PlanInputs::seq_state_bytes`]).
#[derive(Clone, Copy)]
struct Beside<'a> {
    reserve: u64,
    mtp: Option<&'a MtpInputs>,
    /// The resident sequences the load steps as one pass; the plan's NVMe
    /// tier arena is floored for their columns
    /// ([`placement::HostTotals::step_slots`]).
    slots: usize,
}

impl<'a> Beside<'a> {
    /// A plan with no draft and no reserve.
    const fn none() -> Self {
        Beside::reserve(0)
    }

    /// A plan with no draft, `reserve` bytes set aside.
    const fn reserve(reserve: u64) -> Self {
        Beside {
            reserve,
            mtp: None,
            slots: 1,
        }
    }

    /// A plan of a load that carries `mtp`, `reserve` bytes set aside.
    const fn draft(reserve: u64, mtp: &'a MtpInputs) -> Self {
        Beside {
            reserve,
            mtp: Some(mtp),
            slots: 1,
        }
    }

    /// The same plan for a load that serves `slots` resident sequences.
    const fn slots(self, slots: usize) -> Self {
        Beside { slots, ..self }
    }
}

/// What a plan of a qwen4exp file is made from, read from its headers.
#[derive(Debug)]
pub struct PlanInputs {
    /// Every tensor with its role, and the model's layer and expert counts.
    pub model: ModelTensors,
    /// The typed model description: the one owner of the file's shape. The
    /// coverage check, the layout of each layer's bytes and every reader of
    /// a width, a count or a context read it.
    pub spec: ModelSpec,
    /// Each layer's recurrent and cache bytes.
    pub kv: KvLayout,
    /// The host's available bytes when the inputs were read, with the
    /// reading that decided ([`workstation::host_available_read`]): the PLE
    /// split table's tier follows it ([`placement::row_table_tier`]): on the host
    /// while the room holds the plan with the table there, else on the NVMe
    /// tier; the routed experts the room still cannot hold follow it there
    /// ([`placement::expert_nvme_tier`]). A gate that plans an arm by a room
    /// of its own sets it, read [`HostRead::Given`]. Part-source tables stay
    /// on NVMe regardless of this room ([`PlanInputs::row_source`]).
    ///
    /// The effective room is [`Plan::plan_at`]'s: the reading's plan room,
    /// capped by the machine's host room and unified pool.
    pub room: (u64, HostRead),
    /// A part source's rows stay on NVMe, with room for each stored plane:
    /// the PLE table of a split that does not hold it as one file run (a
    /// header alone, or a checkpoint folder whose part source makes it),
    /// which the host cannot read where the split stores it.
    pub row_source: placement::RowTableSource,
    /// The arena's bytes `BLOOMERY_NVTIER_BYTES` gave the split dial
    /// ([`workstation::nvtier_arena_given`]), `None` unset; the split takes it
    /// as its `given` ([`placement::expert_nvme_tier`]). A gate that plans an
    /// arm by an arena of its own sets it.
    pub arena: Option<u64>,
    /// The page a host-capable room takes on the plan's stage card — the
    /// least common multiple of the card's and the host's VMM granularities
    /// (`gpu`'s `host_page`) — which the plan's page rounding for the K/V
    /// planes reads under `BLOOMERY_KV_HOST` ([`PlanLevers::kv_host`]):
    /// [`PlanInputs::room_padding`] rounds the planes at it under `spill`,
    /// and a plan under `all` counts the planes' whole bytes against its
    /// host room at it ([`PlanInputs::kv_host_bytes`]), refused by name
    /// without it. `None` unset and under `off`; a binary that plans under
    /// the lever reads it once and sets it, as a gate sets
    /// [`PlanInputs::room`].
    pub kv_host_page: Option<u64>,
    /// The rule of what a load of these inputs captures past its load reading (its drafts and
    /// rounds): every plan derives its captures from its own slots, draft and context
    /// ([`CaptureRule::of`]) and counts their graphs as the stage card's graphs term, reserved
    /// before the experts ([`PlanInputs::graphs_bytes`]); `None` captures nothing. The seat sets
    /// it once, before its first plan, and its capture calls read the same rule.
    pub captures: Option<CaptureRule>,
}

/// The nodes a layer of a captured Qwen3.8 pass holds, at most: [derived] from the verify pass
/// of 2 rows the two-slot gate load captured (1,381 nodes over 48 layers, 28.8 a layer), rounded
/// up past a round's second slot's sequence launches (its embedding, its PLE conv and each
/// selecting layer's three over a q8_0 cache).
pub const PASS_LAYER_NODES: u64 = 30;

/// The nodes of a captured Qwen3.8 MTP draft walk, at most: the device program's count at its
/// widest walk of 4 rows with a Q6_K head (the draft's input pack's 2 + 2, its attention site's
/// 11, its feed-forward site's 15, its head site's 5 with the quantize, and the two copies).
pub const WALK_NODES: u64 = 38;

/// Why a plan was refused.
#[derive(Debug, thiserror::Error)]
pub enum PlaceError {
    /// The placement could not be built.
    #[error("{0}")]
    Placement(#[from] PlacementError),
    /// A load whose ubatch is outside its context or supported width.
    #[error("ubatch {ubatch}: expected 1..=min({ctx_max}, {UBATCH_PLANNED})")]
    Ubatch { ctx_max: u64, ubatch: u64 },
    /// A planning callback returned without handing on its plan.
    #[error("widen_card_route: the planning callback returned no plan")]
    MissingPlan,
    /// The plan was built and breaks these invariants, every one of them.
    #[error("the plan breaks its invariants: {}", joined(.0))]
    Broken(Vec<Violation>),
    /// A context of no position, or of more than the kernels take.
    #[error(
        "ctx_max {ctx_max}: a context of 1 to {KERNEL_POSITIONS} positions (the QSA passes \
         take the context as a u32 launch argument, the selected flash reads u32 cache rows)"
    )]
    Positions { ctx_max: u64 },
    /// A context past the one the file was trained at ([`serve_ctx`]).
    #[error(
        "a context of {ctx} positions: the file was trained at {trained} (context_length), and a \
         load serves at most {cap}; YaRN scaling past the trained context is not implemented"
    )]
    PastTrained { ctx: u64, trained: u64, cap: u64 },
    /// A draft planned beside a machine of other than one card.
    #[error("the MTP draft is planned on the target's one card; the machine has {cards} cards")]
    DraftCards { cards: usize },
    /// The draft's plan put some of its routed experts off the card.
    #[error(
        "the MTP layer's card holds {held} of its {experts} routed experts; its program runs \
         every one on the card"
    )]
    DraftExperts { held: u64, experts: u64 },
    /// The reduced head's row list, refused.
    #[error(transparent)]
    HeadRows(#[from] HeadRowsError),
    /// A machine with an expert tier card, planned with every routed expert
    /// on the host: the tier would hold none. The wrapped refusal is the
    /// planner's own; this text carries what it lacks — the lever that made
    /// the all-host plan (`BLOOMERY_QWEN38_EXPERTS=host`) and the plan that
    /// runs the card experts (plan (b′)).
    #[error(
        "the machine has the expert tier card {tier}, and the plan puts every routed expert on \
         the host (BLOOMERY_QWEN38_EXPERTS=host): the tier would hold none; plan (b′) runs the \
         card experts"
    )]
    TierHost {
        tier: String,
        /// The planner's own refusal of the tier card.
        origin: Box<PlacementError>,
    },
    /// A machine with an expert tier card. [`PlanInputs::plan_rule`] does not
    /// return it: a tier machine is planned. Callers that match every refusal
    /// still name it.
    #[error(
        "the machine has the expert tier card {tier}; the program this plan is for hangs no \
         expert tier"
    )]
    Tier { tier: String },
    /// The stage card's MTP draft reserve ([`MTP_RESERVE`]) is not the one
    /// the plan needs: none for a plan without the draft or on a machine with
    /// no tier card, the draft's card bytes for a draft beside a tier.
    #[error(
        "card {card} reserves {got:?} B as \"{MTP_RESERVE}\"; this plan needs {}",
        want.map_or("no such row".to_string(), |b| format!("one row of {b} B"))
    )]
    DraftReserve {
        card: String,
        got: Vec<u64>,
        want: Option<u64>,
    },
    /// The stage card's reserve for the card route's run of the whole
    /// ubatch ([`ROUTE_UNIT_RESERVE`]) is not the one a load of ubatches of
    /// up to `u` positions reads ([`card_route_run`]).
    #[error(
        "card {card} reserves {got:?} B as \"{ROUTE_UNIT_RESERVE}\"; a load of ubatches of up to \
         {u} positions reads no such row or one of {want} B"
    )]
    RouteUnitReserve {
        card: String,
        got: Vec<u64>,
        u: u64,
        want: u64,
    },
    /// The stage card's reserve for the activations' MMA forms
    /// ([`ACT_FORMS_RESERVE`]) is not the one a load of ubatches of up to `u`
    /// positions reads ([`act_forms_bytes`]).
    #[error(
        "card {card} reserves {got:?} B as \"{ACT_FORMS_RESERVE}\"; a load of ubatches of up to \
         {u} positions reads no such row or one of at least {want} B"
    )]
    ActFormsReserve {
        card: String,
        got: Vec<u64>,
        u: u64,
        want: u64,
    },
    /// The stage card's reserve for the matrices long prompts read as 8-bit planes
    /// ([`prompt_twin_reserve`]) is not the one a load of ubatches of up to `u`
    /// positions holds ([`PlanInputs::prompt_twin_held`]).
    #[error(
        "card {card} reserves {got:?} B for the matrices long prompts read as 8-bit planes; a load of \
         ubatches of up to {u} positions reads no such row or one of at least {want} B"
    )]
    PromptTwinReserve {
        card: String,
        got: Vec<u64>,
        u: u64,
        want: u64,
    },
    /// A `BLOOMERY_PASS_WEIGHTS` the Qwen3.8 body's prompts cannot run
    /// ([`PlanInputs::settle_prompt_twins`]).
    #[error("{}={}: {why}; file runs here", bloomery_levers::PASS_WEIGHTS, word.as_str())]
    PromptWeights {
        word: PassWeights,
        why: &'static str,
    },
    /// A plan of no resident sequence slot.
    #[error("{slots} resident sequence slots: a plan serves at least one")]
    Slots { slots: usize },
    /// The heads a load's passes make do not fit beside the stage card's other terms.
    #[error(
        "card {card}: the passes' heads take {heads} B and {left} B are left beside the plan's \
         other terms ({short} B short)"
    )]
    PassHeadsOver {
        card: String,
        heads: u64,
        left: u64,
        short: u64,
    },
    /// The graphs a load captures past its reading do not fit beside the stage card's other
    /// terms.
    #[error(
        "card {card}: the graphs the load captures past its reading take {graphs} B and {left} B \
         are left beside the plan's other terms ({short} B short)"
    )]
    GraphsOver {
        card: String,
        graphs: u64,
        left: u64,
        short: u64,
    },
    /// Captures set on inputs whose program has no count of a captured graph's nodes.
    #[error(
        "the {program} program counts no captured graph's nodes: its load captures nothing past its reading"
    )]
    GraphNodes { program: &'static str },
    /// A target matrix an MTP draft file borrows ([`PlanInputs::mtp_borrows`])
    /// absent, or in another format than the one the draft's program reads.
    #[error(
        "the target's {name} is {}; the MTP draft reads the target's token_embd as Q8_0 or BF16 \
         and its output as {}",
        ty.map_or("absent".to_string(), |t| t.to_string()),
        mtp::output_types()
    )]
    DraftBorrow { name: String, ty: Option<GgmlType> },
}

impl PlanRefusal for PlaceError {
    fn placement(&self) -> Option<&PlacementError> {
        match self {
            Self::Placement(e) => Some(e),
            _ => None,
        }
    }

    fn violations(&self) -> Option<&[Violation]> {
        match self {
            Self::Broken(v) => Some(v),
            _ => None,
        }
    }
}

/// The planner's refusal of a tier card on the all-host plan
/// (`PlacementError::HostRoutedTier`), wrapped as the program's own
/// ([`PlaceError::TierHost`]); every other refusal passes through.
fn tier_host(e: PlacementError) -> PlaceError {
    let PlacementError::HostRoutedTier { card, .. } = &e else {
        return PlaceError::Placement(e);
    };
    PlaceError::TierHost {
        tier: card.clone(),
        origin: Box::new(e),
    }
}

/// A description run by the Qwen3.5 body or the Qwen3.8 body, which these
/// inputs plan; any other program, or none, is refused naming it.
fn refuse_other_program(spec: &ModelSpec) -> Result<(), PlacementError> {
    let program = program_of(spec.arch);
    if matches!(program, Some(Program::Qwen35Body | Program::Qwen38Body)) {
        return Ok(());
    }
    Err(architecture_is(&format!(
        "{}, run by {}; this plan is for the programs {} and {}",
        spec.arch.name(),
        program.map_or("no program", Program::name),
        Program::Qwen35Body.name(),
        Program::Qwen38Body.name()
    )))
}

impl PlanInputs {
    /// The page a host-capable room takes ([`PlanInputs::kv_host_page`]),
    /// refused by name where the binary that plans under `BLOOMERY_KV_HOST`
    /// did not read it: the plan's page rounding for the planes has no page
    /// to read.
    fn kv_host_page_of(&self) -> Result<u64, PlacementError> {
        self.kv_host_page.ok_or_else(|| PlacementError::Metadata {
            key: "BLOOMERY_KV_HOST".to_owned(),
            detail: "the page a host-capable room takes was not read; a binary that plans under \
                     the lever reads it once (gpu's host_page) and sets PlanInputs::kv_host_page"
                .to_owned(),
        })
    }

    /// Bytes beyond the positional rows that room-backed stores can hold on a stage card
    /// holding every layer ([`PlanInputs::card_room_padding`] over `0..layers`, the draft's
    /// planes on it): every buffer rounded independently on every resident slot, and the
    /// device's shared spare pages. `page` is read when the stage card opens. `kv` is the K/V
    /// planes' backing (`BLOOMERY_KV_HOST`): under `spill` the planes round at the page a
    /// host-capable room takes ([`PlanInputs::kv_host_page`]), not the card's own granularity,
    /// and the device holds that room's spare page beside the card rooms'; under `all` the
    /// planes hold no card bytes, so they add no card padding and their whole bytes sit on the
    /// host ([`PlanInputs::kv_host_bytes`]), their room's spare page still on the card. A layout
    /// that declares no rooms (a file without the selector: plain buffers, counted whole in the
    /// layer's bytes) pads nothing.
    pub fn room_padding(
        &self,
        ctx: u64,
        slots: u64,
        drafts: bool,
        page: u64,
        kv: KvHost,
    ) -> Result<u64, PlacementError> {
        let layers = self.kv.rooms().map_or(0, PosLayout::layers);
        self.card_room_padding(0..layers, (ctx, slots), drafts, page, kv)
    }

    /// The bytes beyond the positional rows that the room-backed stores of the card holding
    /// `layers` can hold ([`slots::card_padding`]): each of its layers' buffers rounded on every
    /// slot and the spare pages once, a card with no room layer paying none. `drafts` puts the
    /// draft's planes on this card.
    fn card_room_padding(
        &self,
        layers: std::ops::Range<usize>,
        (ctx, slots): (u64, u64),
        drafts: bool,
        page: u64,
        kv: KvHost,
    ) -> Result<u64, PlacementError> {
        assert!(page > 0, "the device allocation granularity is positive");
        if self.kv.rooms().is_none() {
            return Ok(0);
        }
        let host_page = match kv {
            KvHost::Off => None,
            KvHost::Spill | KvHost::Experts | KvHost::All => Some(self.kv_host_page_of()?),
        };
        let rooms = self.rooms_declared()?;
        let past = || PlacementError::CardBytesPastU64 {
            card: "room-backed stores".to_owned(),
        };
        let draft = if drafts {
            let g = self.spec.gqa().ok_or_else(past)?;
            let draft = PosLayout::new(vec![plane_bufs(
                (g.kv_heads as usize, g.head_dim as usize),
                self.kv.kv_pair(),
                Access::Scan,
            )]);
            Some(draft.padding(0, ctx, |_| Some(page)).ok_or_else(past)?)
        } else {
            None
        };
        slots::card_padding(rooms, layers, (ctx, slots), (page, host_page), kv, draft)
            .ok_or_else(past)
    }

    /// The layout's rooms, refused by name on a layout that declares none (a file without the
    /// selector: its stores are plain buffers).
    fn rooms_declared(&self) -> Result<&PosLayout, PlacementError> {
        self.kv.rooms().ok_or_else(|| PlacementError::Metadata {
            key: "the stores' rooms".to_owned(),
            detail: "this layout declares none: a file without the selector holds its cache in \
                     plain buffers"
                .to_owned(),
        })
    }

    /// The whole bytes the K/V planes of a host-backed store
    /// (`BLOOMERY_KV_HOST=all`) hold on the host at `ctx` positions over
    /// `slots` resident sequences: every selecting layer's planes, each plane
    /// buffer rounded at the page a host-capable room takes
    /// ([`PlanInputs::kv_host_page`]) — the pages the rooms hold once their
    /// sequences reach every position. What the plan counts against its host
    /// room ([`Plan::kv_host_planes`]).
    pub fn kv_host_bytes(&self, ctx: u64, slots: u64, page: u64) -> Result<u64, PlacementError> {
        assert!(page > 0, "the page a host-capable room takes is positive");
        let rooms = self.rooms_declared()?;
        let past = || PlacementError::Metadata {
            key: "the K/V planes on the host".to_owned(),
            detail: "the planes' bytes over the resident slots pass u64".to_owned(),
        };
        let mut whole = 0u64;
        for layer in 0..rooms.layers() {
            whole = rooms
                .host_whole(layer, ctx, page)
                .and_then(|w| whole.checked_add(w))
                .ok_or_else(past)?;
        }
        whole.checked_mul(slots).ok_or_else(past)
    }

    /// What a plan under `kv` counts against its host room for the K/V planes of a host-backed
    /// store at `ctx` positions over `slots` resident sequences, and the part of it the plan's
    /// `floor` reaches ([`Plan::kv_host_planes`]): under `all` the planes' whole bytes
    /// ([`PlanInputs::kv_host_bytes`]) and the floor's share of them; under `spill` the pages
    /// past the floor ([`kv_host_room`]) and none at it; `None` under `off`, or under `spill`
    /// with no floor in force (the card holds the cap) or on a layout that declares no rooms (a
    /// file without the selector). The page a host-capable room takes is read here, refused by
    /// name where unread.
    fn kv_host_charge(
        &self,
        floor: Option<u64>,
        (ctx, slots): (u64, u64),
        kv: KvHost,
    ) -> Result<Option<(u64, u64)>, PlacementError> {
        match kv {
            KvHost::Off => Ok(None),
            KvHost::All => {
                let page = self.kv_host_page_of()?;
                let bytes = self.kv_host_bytes(ctx, slots, page)?;
                let at_floor = match floor {
                    Some(f) => self.kv_host_bytes(f.min(ctx), slots, page)?,
                    None => bytes,
                };
                Ok(Some((bytes, at_floor)))
            }
            KvHost::Spill | KvHost::Experts => {
                let Some(rooms) = self.kv.rooms() else {
                    return Ok(None);
                };
                let page = self.kv_host_page_of()?;
                let bytes = kv_host_room(&rooms.times(slots), ctx, floor, KvHost::Spill, page);
                Ok((bytes > 0).then_some((bytes, 0)))
            }
        }
    }

    /// The plan's terms of the hint of where the card stops holding one slot's K/V under the
    /// default f16 cache and under q8_0 ([`slots::KvSpillTerms`]) for the `plan` this load runs:
    /// `slots` resident sequences of `ctx` positions, `format_set` the user's own choice of cache
    /// format. The loaded card gives the free bytes and whether its room holds for the pooled
    /// keys' growth ([`slots::KvSpillTerms::hint`]), which then answers `None` where there is
    /// nothing to say: the backing is not `spill` or no floor is in force, the user chose the
    /// format, or f16 holds the whole context. `None` here where the layout declares no rooms (a
    /// file without the selector) or the placement is not one card holding every layer with a
    /// card of its own (several cards, a tier or a unified pool: the room's free bytes are
    /// another card's there). q8_0 is priced against the same free bytes, not a plan of its own.
    ///
    /// # Errors
    ///
    /// The page a host-capable room takes unread ([`PlanInputs::kv_host_page`]).
    pub fn kv_spill_terms(
        &self,
        plan: &Plan<'_>,
        (ctx, slots): (u64, u64),
        format_set: bool,
    ) -> Result<Option<slots::KvSpillTerms>, PlacementError> {
        let [card] = plan.machine.cards.as_slice() else {
            return Ok(None);
        };
        if !plan.machine.tiers.is_empty()
            || plan.machine.unified().is_some()
            || !plan.kv_host.spills()
            || plan.kv_floor.is_none()
        {
            return Ok(None);
        }
        let (as_f16, as_q8) = (self.kv.in_format(false), self.kv.in_format(true));
        let (Some(f16), Some(q8)) = (as_f16.rooms(), as_q8.rooms()) else {
            return Ok(None);
        };
        Ok(Some(slots::KvSpillTerms {
            f16: f16.times(slots),
            q8: q8.times(slots),
            floor: plan.kv_floor,
            ctx,
            host: plan.kv_host,
            format_set,
            margin_bytes: card.margin_bytes,
            page: self.kv_host_page_of()?,
        }))
    }

    /// `machine`'s cards with the page rounding of room-backed stores reserved, each card its own
    /// ([`PlanInputs::card_room_padding`] over the layers it holds; the draft's planes on the
    /// first): what every plan of a load that backs its stores by room counts before admission.
    /// `kv` is the
    /// K/V planes' backing ([`BLOOMERY_KV_HOST`]), as the plan's levers hold
    /// it.
    pub fn reserve_room(
        &self,
        machine: &mut Machine,
        (ctx, slots, drafts): (u64, u64, bool),
        page: u64,
        kv: KvHost,
    ) -> Result<(), PlacementError> {
        for (i, card) in machine.cards.iter_mut().enumerate() {
            let padding = self.card_room_padding(
                card.layers.clone(),
                (ctx, slots),
                drafts && i == 0,
                page,
                kv,
            )?;
            card.reserves
                .push(("store page rounding".to_owned(), padding));
        }
        Ok(())
    }

    /// `split`'s description and its tensors' roles, then the host's room
    /// ([`PlanInputs::describe`]), the first that fails being the error; then
    /// the file is refused if it has a feature the engine does not run
    /// ([`PlacementError::Unimplemented`], every one listed).
    pub fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        let inputs = PlanInputs::describe(split)?;
        let missing = inputs.unimplemented();
        if missing.is_empty() {
            Ok(inputs)
        } else {
            Err(PlacementError::Unimplemented(missing))
        }
    }

    /// The target's matrices an MTP draft file borrows, `token_embd` and
    /// `output`, each in a format the draft's program reads: `token_embd`
    /// Q8_0 or BF16 (the embedding rows read either), `output` one of
    /// [`mtp::head_kind`]'s forms (the kernel table's head types, one owner with it in
    /// [`mtp::output_form`]); else the first that is absent or another
    /// format, by name ([`PlaceError::DraftBorrow`]). [`MtpInputs::read`]
    /// refuses a draft by it; the Qwen3.8 seat's unset `BLOOMERY_DRAFT`
    /// drafts nothing by it.
    pub fn mtp_borrows(&self) -> Result<(), PlaceError> {
        for (name, borrowed) in [(names::token_embd(), false), (names::output(), true)] {
            let ty = self
                .model
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.ty);
            let ok = if borrowed {
                mtp::output_form(ty.unwrap_or(GgmlType::F32)).is_some()
            } else {
                ty.is_some_and(|t| crate::placement::kernels::embed(t).is_some())
            };
            if !ok {
                return Err(PlaceError::DraftBorrow { name, ty });
            }
        }
        Ok(())
    }

    /// [`PlanInputs::read`] without the refusal of unimplemented features:
    /// the file's description and this host's room
    /// ([`workstation::host_available_read`]), a room that cannot be read
    /// refused by name — the PLE table's tier would follow a room nobody
    /// read. The room is read after the file's description, through the
    /// same steps as [`PlanInputs::describe_in`].
    pub fn describe(split: &Split) -> Result<PlanInputs, PlacementError> {
        Self::describe_with(split, || {
            workstation::host_available_read().map_err(PlacementError::HostRoom)
        })
    }

    /// The file's description with `room` as the host's room, no host read
    /// for it: another machine's plan checked from this one, `room` that
    /// machine's bytes and how they were read. The arena is still this
    /// process's `BLOOMERY_NVTIER_BYTES`, as in [`PlanInputs::describe`].
    pub fn describe_in(split: &Split, room: (u64, HostRead)) -> Result<PlanInputs, PlacementError> {
        Self::describe_with(split, || Ok(room))
    }

    /// The file's description and roles (`arch::spec_placed`, the one read of
    /// its headers) and the KV layout they give, then the room `room` gives,
    /// then the arena, the first that fails being the error. A file whose
    /// description runs on neither the Qwen3.5 nor the Qwen3.8 body is
    /// refused by name.
    fn describe_with(
        split: &Split,
        room: impl FnOnce() -> Result<(u64, HostRead), PlacementError>,
    ) -> Result<PlanInputs, PlacementError> {
        let read = crate::arch::spec_placed(split)?;
        let (spec, model) = (read.spec, read.tensors);
        refuse_other_program(&spec)?;
        let kv = KvLayout::of_spec(&spec)?;
        let room = room()?;
        let arena = workstation::nvtier_arena_given().map_err(PlacementError::HostRoom)?;
        Ok(PlanInputs {
            model,
            spec,
            kv,
            room,
            row_source: match split.place(&names::per_layer_token_embd()) {
                Some(gguf::Place::File { .. }) | None => placement::RowTableSource::Split,
                Some(_) => placement::RowTableSource::Parts,
            },
            arena,
            kv_host_page: None,
            captures: None,
        })
    }

    /// The inputs of a load that verifies drafted rows or not (`verifies`,
    /// [`KvLayout::of_spec_verifying`]): a Qwen3.6 load that verifies keeps
    /// a verify record of [`PASS_ROWS`] rows beside each GDN layer's lane,
    /// and the plan, the whole-fit verdict and the sequences' stores all
    /// price the one layout. The layout's q8_0 form ([`KvLayout::in_q8`]) is
    /// kept.
    ///
    /// # Errors
    ///
    /// The layout's refusal of the description ([`KvLayout::of_spec_verifying`]).
    pub fn verifying(mut self, verifies: bool) -> Result<PlanInputs, PlacementError> {
        let kv = self.kv.kv;
        self.kv = KvLayout::of_spec_verifying(&self.spec, verifies)?;
        self.kv.kv = kv;
        Ok(self)
    }

    /// Ask the load for the trunk's hyper-connection downs and ups in Q8_0
    /// planes ([`Role::HyperBottleneck`]) where the file holds them in bf16,
    /// and answer how many it has. A step reads each whole, 34 bytes a 32
    /// values in place of 64. An inject, a merged `[down | inject]` and the
    /// head's own mix keep the file's type.
    pub fn bottlenecks_in_q8(&mut self) -> usize {
        let mut asked = 0;
        for t in &mut self.model.tensors {
            let named = t.name.split_once('.').is_some_and(|(_, rest)| {
                rest.split_once('.').is_some_and(|(_, stem)| {
                    matches!(
                        stem,
                        "hc_attn_down.weight"
                            | "hc_attn_up.weight"
                            | "hc_ffn_down.weight"
                            | "hc_ffn_up.weight"
                    )
                })
            });
            if named && t.role == Role::HyperConnection && t.ty == GgmlType::BF16 {
                t.role = Role::HyperBottleneck;
                asked += 1;
            }
        }
        asked
    }

    /// Every feature of the file the engine does not run, as
    /// [`coverage::check`] lists them. Empty for a file the program runs.
    pub fn unimplemented(&self) -> Vec<Unimplemented> {
        coverage::check(&self.spec, &self.model)
    }

    /// The file's layers and the card bytes a position of the ubatch walk
    /// holds in the quantized forms its wide dense sites read: for each width
    /// the walk's rows hold, the forms the layers' dense matrices of that row
    /// width read ([`kernels::wide_act_bytes`]), the one rule the load
    /// allocates them by. A machine counts them beside the walk's other rows
    /// ([`machine_for_route`]).
    #[must_use]
    pub fn stack(&self) -> Stack {
        let dense = |t: &&ModelTensor| {
            t.layer.is_some_and(|l| l < self.model.layers)
                && t.dims.len() == 2
                && matches!(
                    t.role,
                    Role::Attention | Role::SharedExpert | Role::DenseFfn | Role::EngramDense
                )
        };
        let mut widths: Vec<u64> = self
            .model
            .tensors
            .iter()
            .filter(dense)
            .map(|t| t.dims[0])
            .collect();
        widths.sort_unstable();
        widths.dedup();
        let act_token_bytes = widths
            .into_iter()
            .map(|k| {
                let tys = self
                    .model
                    .tensors
                    .iter()
                    .filter(dense)
                    .filter(|t| t.dims[0] == k)
                    .map(|t| t.ty);
                kernels::wide_act_bytes(tys, 1, k)
            })
            .sum();
        Stack {
            layers: self.spec.layers.len(),
            act_token_bytes,
        }
    }

    /// The matrices a unit of [`kernels::TWIN_ROWS`] rows or more reads as
    /// 8-bit planes made of them on the card under `word`, by the slot they take
    /// turns in: a slot a role ([`prompt_twin_roles`]), so that a layer's planes
    /// stand together and a walk, whose units run a layer one after another,
    /// writes each once. A matrix of a type with no such planes
    /// ([`kernels::TwinForm::takes`]) is not listed: the file's values are read. A
    /// merged `[qkv | z]` matrix is listed as the two the load splits it into.
    /// Behind them, in a form made of values too, the connections' downs, a slot a
    /// sub-layer ([`PlanInputs::connection_twins`]).
    /// Empty for a word that reads none and for a file the Qwen3.8 body does not
    /// run. The load makes its slots of this list.
    #[must_use]
    pub fn prompt_twin_slots(&self, word: PassWeights) -> Vec<Vec<PromptTwin>> {
        if program_of(self.spec.arch) != Some(Program::Qwen38Body) {
            return Vec::new();
        }
        let tensors: std::collections::HashMap<&str, &ModelTensor> = (self.model.tensors.iter())
            .filter(|t| t.dims.len() == 2)
            .map(|t| (t.name.as_str(), t))
            .collect();
        let find = |name: &str| tensors.get(name).map(|t| (t.ty, t.dims[0], t.dims[1]));
        // The two a merged matrix splits into: the gate's rows are the output projection's width.
        let merged = |l: usize, name: &str| {
            let gates = name == names::attn_gate(l);
            if !gates && name != names::attn_qkv(l) {
                return None;
            }
            let (ty, k, rows) = find(&names::attn_qkv_gate(l))?;
            let (_, gate, _) = find(&names::ssm_out(l))?;
            let rows = if gates { gate } else { rows.checked_sub(gate)? };
            Some((ty, k, rows))
        };
        let Some(form) = prompt_twin_form(word) else {
            return Vec::new();
        };
        let slots = prompt_twin_roles(word).iter().map(|role| {
            let of = (0..self.model.layers).flat_map(|l| role.iter().map(move |name| (l, name(l))));
            of.filter_map(|(l, name)| {
                let (ty, k, rows) = find(&name).or_else(|| merged(l, &name))?;
                (form.takes(ty)).then_some(PromptTwin {
                    name,
                    below: None,
                    rows,
                    k,
                    mix: false,
                })
            })
            .collect::<Vec<_>>()
        });
        let matrix = |name: &str| tensors.get(name).copied();
        let mixes = (form.takes_values()).then(|| self.connection_twins(matrix));
        slots
            .chain(mixes.into_iter().flatten())
            .filter(|slot| !slot.is_empty())
            .collect()
    }

    /// The hyper-connections' downs a long unit reads as int8 planes, each with the inject's rows below its own, the
    /// attention connections' in one slot and the feed-forward ones' in another; none unless the card holds the down and
    /// the up of every connection, the output's too, in BF16 words and every inject's rows in f32, with streams of whole
    /// runs of 256 and no more of them than the int8 norm takes ([`kernels::INT8_NORM_RUNS`]), which is what the wide mix
    /// over such planes reads (`hc_gated/int8.rs`). The card's form is asked and not the file's type, which a load can
    /// hold otherwise ([`PlanInputs::bottlenecks_in_q8`]). `find` is a matrix of the file by its name.
    fn connection_twins<'a>(
        &self,
        find: impl Fn(&str) -> Option<&'a ModelTensor>,
    ) -> [Vec<PromptTwin>; 2] {
        use names::Sub::{Attn, Ffn};
        let held = |name: &str, forms: &[CardFormat]| {
            let holds = |t: &&ModelTensor| {
                (self.model.card_format(t)).is_some_and(|form| forms.contains(&form))
            };
            find(name).filter(holds).map(|t| (t.dims[0], t.dims[1]))
        };
        let values = |name: &str| held(name, &[CardFormat::Bf16Raw]);
        let floats = |name: &str| held(name, &[CardFormat::F32, CardFormat::Bf16AsF32]);
        // A down and its inject's rows are two tensors of a file, or one the load splits.
        let down = |l, sub| {
            let of = |(k, rows), below| PromptTwin {
                name: names::hc_down(l, sub),
                below: Some(names::hc_inject(l, sub)),
                rows: rows + below,
                k,
                mix: true,
            };
            let apart = || {
                let (down, low) = (
                    values(&names::hc_down(l, sub))?,
                    floats(&names::hc_inject(l, sub))?,
                );
                (down.0 == low.0).then(|| of(down, low.1))
            };
            (apart()).or_else(|| values(&names::hc_down_inject(l, sub)).map(|both| of(both, 0)))
        };
        let layers = 0..self.model.layers;
        let run = streams(&self.spec) as u64 * kernels::INT8_RUN;
        let whole = |k: u64| k.is_multiple_of(run) && k <= kernels::INT8_NORM_RUNS * run;
        let every = values(&names::output_hc_down()).is_some_and(|d| whole(d.0))
            && values(&names::output_hc_up()).is_some()
            && (layers.clone()).all(|l| {
                [Attn, Ffn].into_iter().all(|sub| {
                    down(l, sub).is_some_and(|d| whole(d.k))
                        && values(&names::hc_up(l, sub)).is_some()
                })
            });
        [Attn, Ffn].map(|sub| {
            let of = layers.clone().filter(|_| every);
            of.filter_map(|l| down(l, sub)).collect()
        })
    }

    /// The card bytes a load of ubatches of up to `u` positions holds on `card`
    /// for the matrices its long prompts read as 8-bit planes under `word`: the slots of
    /// [`PlanInputs::prompt_twin_slots`], each as large as its largest matrix, what the
    /// form holds once beside them ([`TwinForm::once_bytes`]), and
    /// the same form of the rows they multiply, one a row width, where `card` does not
    /// reserve it already: [`ACT_FORMS_RESERVE`] is of the MXFP8 one. A connection's rows stand in
    /// the mixes' scratch instead ([`PromptTwin::mix`]). 0
    /// where no unit is long enough to read one, and for a file with none.
    #[must_use]
    pub fn prompt_twin_bytes(&self, card: &Card, u: u64, word: PassWeights) -> u64 {
        let Some(form) = prompt_twin_form(word).filter(|_| u >= kernels::TWIN_ROWS) else {
            return 0;
        };
        let slots = self.prompt_twin_slots(word);
        if slots.is_empty() {
            return 0;
        }
        let planes = (slots.iter())
            .map(|slot| form.slot_bytes(slot.iter().map(|m| (m.rows, m.k))))
            .sum::<u64>()
            + form.once_bytes();
        let held = form == TwinForm::Mxfp8 && !reserve_rows(card, ACT_FORMS_RESERVE).is_empty();
        if held {
            return planes;
        }
        let dense = slots.iter().flatten().filter(|m| !m.mix);
        let mut widths: Vec<u64> = dense.map(|m| m.k).collect();
        widths.sort_unstable();
        widths.dedup();
        planes
            + widths
                .into_iter()
                .map(|k| form.act_bytes(u, k))
                .sum::<u64>()
    }

    /// What a load of ubatches of up to `u` positions whose stage card is `card` lacks
    /// to read `word`'s matrices as 8-bit planes, one word and in words, `None` where it can:
    /// the native FP8 and int8 products (`native`, of the build), units as long as the planes
    /// are made for, or a matrix of `word`'s with such planes.
    fn prompt_twin_lacks(
        &self,
        card: &Card,
        u: u64,
        (word, native): (PassWeights, bool),
    ) -> Option<(&'static str, &'static str)> {
        if !native {
            Some((
                "no-fp8-product",
                "this build has no native FP8 and int8 products",
            ))
        } else if u < kernels::TWIN_ROWS {
            Some((
                "short-units",
                "its prompt units are shorter than 128 rows, which read the file's values",
            ))
        } else if self.prompt_twin_bytes(card, u, word) == 0 {
            Some((
                "no-low-bit",
                "the file holds no dense matrix it would read as 8-bit planes",
            ))
        } else {
            None
        }
    }

    /// Why an unset `BLOOMERY_PASS_WEIGHTS` does not run `word` on such a load, one
    /// word, `None` where nothing keeps it: what the load lacks
    /// ([`PlanInputs::prompt_twin_lacks`]), a file whose connections alone it would read so,
    /// with no low-bit matrix, a card that shares the host's memory
    /// (`integrated`), and a model whose prompts were not scored over the planes, one off
    /// the list [`PROMPT_TWIN_SCORED`], the last three of which a named word runs on.
    fn prompt_twin_off(
        &self,
        card: &Card,
        u: u64,
        (word, native, integrated): (PassWeights, bool, bool),
    ) -> Option<&'static str> {
        let scored = PROMPT_TWIN_SCORED.contains(&(self.model.layers, hidden(&self.spec)));
        let slots = self.prompt_twin_slots(word);
        let low_bit = slots.iter().flatten().any(|m| !m.mix);
        (self.prompt_twin_lacks(card, u, (word, native)).map(|l| l.0))
            .or((!low_bit).then_some("no-low-bit"))
            .or(integrated.then_some("integrated-card"))
            .or((!scored).then_some("unscored-model"))
    }

    /// `machine` for what the long prompts of a load of ubatches of up to `u`
    /// positions read of its low-bit dense matrices under `BLOOMERY_PASS_WEIGHTS`
    /// (`named`, `None` unset), and that word: [`PassWeights::Fp8`] and
    /// [`PassWeights::Fp8Shared`], and [`PassWeights::Int8`], set the room of their matrices aside on the
    /// stage card ([`prompt_twin_reserve`]), which the planner takes from the card's
    /// experts and the load reads back ([`PlanInputs::prompt_twin_held`]);
    /// [`PassWeights::File`] leaves the machine as it is. Unset is
    /// [`PassWeights::UNSET_QWEN38`] unless the build, the card or the file keeps the
    /// load from it or its planes have no room beside what the cards hold without them
    /// ([`twins_have_room`]). A named word takes its room whatever it costs
    /// ([`prompt_twin_cost`]). `plan` plans a machine and counts the routed experts it
    /// leaves off the cards ([`Plan`]'s `host.experts`). The machine is settled with its other
    /// reserves in place.
    ///
    /// # Errors
    /// A named word the load cannot run: the NVFP4 ones, whose rounding moves these
    /// mixers' answers too far, and an 8-bit one on a build or a load without it.
    pub fn settle_prompt_twins(
        &self,
        machine: &mut Machine,
        u: u64,
        (named, native, integrated): (Option<PassWeights>, bool, bool),
        plan: impl Fn(&Machine) -> Result<u64, PlaceError>,
    ) -> Result<PassWeights, PlaceError> {
        let asked = (named, PassWeights::UNSET_QWEN38);
        self.settle_prompt_word(machine, u, (asked, native, integrated), plan)
    }

    /// [`PlanInputs::settle_prompt_twins`] where an unset lever runs `unset`.
    fn settle_prompt_word(
        &self,
        machine: &mut Machine,
        u: u64,
        ((named, unset), native, integrated): ((Option<PassWeights>, PassWeights), bool, bool),
        plan: impl Fn(&Machine) -> Result<u64, PlaceError>,
    ) -> Result<PassWeights, PlaceError> {
        let word = named.unwrap_or(unset);
        let Some(stage) = machine
            .cards
            .first_mut()
            .filter(|_| word != PassWeights::File)
        else {
            return Ok(PassWeights::File);
        };
        let Some(reserve) = prompt_twin_reserve(word) else {
            return Err(PlaceError::PromptWeights {
                word,
                why: "the prompts of this model read no NVFP4 in place of a low-bit matrix",
            });
        };
        if named.is_none() {
            let off = self.prompt_twin_off(stage, u, (word, native, integrated));
            if off.is_some() {
                return Ok(PassWeights::File);
            }
        } else if let Some((_, why)) = self.prompt_twin_lacks(stage, u, (word, native)) {
            return Err(PlaceError::PromptWeights { word, why });
        }
        let bytes = self.prompt_twin_bytes(stage, u, word);
        stage.reserves.push((reserve.to_string(), bytes));
        if named.is_none() && !twins_have_room(machine, plan) {
            machine.cards[0].reserves.pop();
            return Ok(PassWeights::File);
        }
        Ok(word)
    }

    /// What the long prompts of the load planned on `card` read of its low-bit dense
    /// matrices: the word whose room the card sets aside and that room's bytes, or
    /// [`PassWeights::File`] and 0 on a card with none, whose load reads the file's
    /// values at every length. Refused by name: two such rows, and one of fewer bytes
    /// than a load of ubatches of up to `u` positions holds
    /// ([`PlanInputs::prompt_twin_bytes`]).
    pub fn prompt_twin_held(&self, card: &Card, u: u64) -> Result<(PassWeights, u64), PlaceError> {
        let rows: Vec<(PassWeights, u64)> = (PROMPT_TWIN_WORDS.into_iter())
            .filter_map(|word| prompt_twin_reserve(word).map(|name| (word, name)))
            .flat_map(|(word, name)| reserve_rows(card, name).into_iter().map(move |b| (word, b)))
            .collect();
        let want = |word| self.prompt_twin_bytes(card, u, word);
        match *rows.as_slice() {
            [] => Ok((PassWeights::File, 0)),
            [(word, b)] if b >= want(word) && want(word) > 0 => Ok((word, b)),
            [(word, _), ..] => Err(PlaceError::PromptTwinReserve {
                card: card.name.clone(),
                got: rows.iter().map(|&(_, b)| b).collect(),
                u,
                want: want(word),
            }),
        }
    }

    /// Why an unset `BLOOMERY_PASS_WEIGHTS` is the file's values on the load planned on
    /// `card`, one word: what [`PlanInputs::settle_prompt_twins`] read, `no-room` where the
    /// planes had none beside what the cards hold without them ([`twins_have_room`]). `None`
    /// where the file's values are what an unset lever runs.
    #[must_use]
    pub fn prompt_file_why(
        &self,
        card: &Card,
        u: u64,
        (native, integrated): (bool, bool),
    ) -> Option<&'static str> {
        let word = PassWeights::UNSET_QWEN38;
        let off = self.prompt_twin_off(card, u, (word, native, integrated));
        (word != PassWeights::File).then_some(off.unwrap_or("no-room"))
    }

    /// The form a load of the file holds its card route's runs in, on a
    /// build that has the native FP4 products or not (`native_fp4`):
    /// [`RouteForm::Native`] where the card reads every routed stack of the
    /// file's layers in NVFP4's planes ([`card_routed`]: a GGUF's NVFP4 or a
    /// checkpoint folder's NVFP4 rows), which the card's experts of any
    /// layers then read in one native launch; [`RouteForm::BothRows`] where
    /// the gates and ups a card may run ([`qwen38_gate_up`]) read
    /// both input forms; [`RouteForm::Rows`] otherwise.
    #[must_use]
    pub fn route_form(&self, native_fp4: bool) -> RouteForm {
        let routed = || {
            self.model.tensors.iter().filter(|t| {
                t.role == Role::RoutedExperts && t.layer.is_some_and(|l| l < self.model.layers)
            })
        };
        if native_fp4 && routed().all(|t| card_routed(t.ty) == Some(CardFormat::Nvfp4Planes)) {
            return RouteForm::Native;
        }
        let [mut grouped, mut blocks32] = [false; 2];
        let gate_up = |t: &&ModelTensor| t.layer.is_some_and(|l| t.name != routed_stacks(l)[2]);
        for t in routed().filter(gate_up) {
            if let Some(gemm) = qwen38_gate_up(t.ty).and_then(|_| kernels::gemm(t.ty)) {
                blocks32 |= kernels::gemm_reads_blocks32(gemm);
                grouped |= !kernels::gemm_reads_blocks32(gemm);
            }
        }
        if grouped && blocks32 {
            RouteForm::BothRows
        } else {
            RouteForm::Rows
        }
    }

    /// One slot of the expert stream a load of the file under `experts` runs: the widest layer's
    /// routed expert ([`place_hybrid::stream_slot_bytes`]), its stacks in the file's blocks or in
    /// NVFP4's planes alike (the ring holds a half in the card stacks' forms and every ring pass
    /// reads either); 0 under [`Experts::Host`], whose plan holds no card expert, so its residency
    /// is `off` and no stream starts. A load that streams reserves the lane's staging of it before
    /// its plan (`workstation::reserve_stream_staging`).
    pub fn stream_slot(&self, experts: Experts) -> Result<u64, PlacementError> {
        if experts == Experts::Host {
            return Ok(0);
        }
        place_hybrid::stream_slot_bytes(&self.model, routed_stacks, self.model.experts)
    }

    /// The expert stream's ring on the stage card of `plan` when its load streams
    /// ([`plan_rings`]), by the one ring rule ([`place_hybrid::plan_ring_last`]): `floor` slots a
    /// half the plan reserved before its experts ([`PlanInputs::ringed`]), grown last to the largest
    /// half of at most the most host experts a routed layer leaves ([`PlanInputs::ring_cap`]) whose
    /// ring ([`ring_bytes_at`]) fits the headroom less the margin and `beside`, the card bytes the
    /// caller counts past the plan's totals (an MTP draft's reserve). A plan of floor 0 with no such
    /// room counts no ring (the body then refuses a split by name: [`ring_cap_bytes`] is 0). Counted
    /// as the card's ring term ([`CardTotals::grow_ring`]).
    fn grow_ring(
        &self,
        plan: &mut Plan<'_>,
        ubatch: u64,
        beside: u64,
        floor: u64,
    ) -> Result<(), PlaceError> {
        if !plan_rings(plan) {
            return Ok(());
        }
        let card = &plan.machine.cards[0];
        let (slot, slots) = self.ring_shape(card, ubatch)?;
        let cap = self.ring_cap(plan)?;
        let room =
            plan.cards[0].headroom_bytes - i128::from(beside) - i128::from(card.margin_bytes);
        let room = u64::try_from(room).unwrap_or(0);
        if let Some((half, bytes)) =
            place_hybrid::plan_ring_last(room, (floor, cap), |h| ring_bytes_at(slot, slots, h))
        {
            plan.cards[0].grow_ring(bytes, half);
        }
        Ok(())
    }

    /// The most host experts a routed layer of `plan` leaves: the most a half of the ring can take.
    fn ring_cap(&self, plan: &Plan<'_>) -> Result<u64, PlaceError> {
        let mut cap = 0;
        for l in 0..self.model.layers {
            let routed = routed_stacks(l)
                .iter()
                .any(|n| self.model.tensors.iter().any(|t| &t.name == n));
            if routed {
                cap = cap.max(plan.host_experts(l)?);
            }
        }
        Ok(cap)
    }

    /// A ring slot's bytes ([`place_hybrid::ring_slot_bytes`]) and the routed slots of its pass's
    /// route on `card` ([`PlanInputs::ring_slots`]): what [`ring_bytes_at`] reads.
    fn ring_shape(&self, card: &Card, ubatch: u64) -> Result<(u64, u64), PlaceError> {
        let slot = place_hybrid::ring_slot_bytes(&self.model, routed_stacks, self.model.experts)?;
        Ok((slot, self.ring_slots(card, ubatch)?))
    }

    /// The ring's floor a load of `plan`'s shape reserves before its experts: its program's
    /// slots a half ([`RING_FLOOR_HALF`] for the Qwen3.8 body, whose router it is derived from;
    /// none for the Qwen3.5 body), no more than the most host experts a routed layer of `plan`
    /// leaves (a half past them holds nothing), and the ring's bytes at it ([`ring_bytes_at`]).
    /// `None` for a floor of 0, a plan whose load does not stream ([`plan_rings`]) and one that
    /// holds no routed expert on its card (its load runs no residency, so no stream starts).
    fn ring_floor(&self, plan: &Plan<'_>, ubatch: u64) -> Result<Option<(u64, u64)>, PlaceError> {
        let half = match program_of(self.spec.arch) {
            Some(Program::Qwen38Body) => RING_FLOOR_HALF,
            _ => 0,
        };
        if half == 0 || !plan_rings(plan) || plan.cards[0].experts == 0 {
            return Ok(None);
        }
        let (slot, slots) = self.ring_shape(&plan.machine.cards[0], ubatch)?;
        let floor = half.min(self.ring_cap(plan)?);
        Ok((floor > 0).then(|| (floor, ring_bytes_at(slot, slots, floor))))
    }

    /// The target `make` plans, with the expert stream's ring by the one ring rule: when the plan
    /// of no reserve streams ([`PlanInputs::ring_floor`]), the plan of the ring's floor reserved
    /// before its experts, the ring grown last from that floor ([`PlanInputs::grow_ring`]); else,
    /// or when the floor leaves the card no routed expert or no plan, the plan of no reserve with
    /// its ring grown from what its experts left. `make(r)` is the caller's target with `r` bytes
    /// more set aside beside its own reserve; `beside` the card bytes the caller counts past the
    /// plan's totals.
    fn ringed<'a>(
        &self,
        ubatch: u64,
        beside: u64,
        make: impl Fn(u64) -> Result<Plan<'a>, PlaceError>,
    ) -> Result<Plan<'a>, PlaceError> {
        let plain = make(0)?;
        if let Some((floor, bytes)) = self.ring_floor(&plain, ubatch)?
            && let Ok(mut plan) = make(bytes)
            && plan.cards[0].experts > 0
        {
            self.grow_ring(&mut plan, ubatch, beside, floor)?;
            return Ok(plan);
        }
        let mut plan = plain;
        self.grow_ring(&mut plan, ubatch, beside, 0)?;
        Ok(plan)
    }

    /// The routed slots of a ring pass's route on `card`: the walk's run
    /// ([`card_route_run`]'s rule: the whole ubatch on a card that holds the run's reserve, else
    /// at most [`CARD_ROUTE_ROWS`] tokens) at the model's experts a token keeps.
    fn ring_slots(&self, card: &Card, ubatch: u64) -> Result<u64, PlaceError> {
        let run = if reserve_rows(card, ROUTE_UNIT_RESERVE).is_empty() {
            ubatch.min(CARD_ROUTE_ROWS)
        } else {
            ubatch
        };
        let n_used = self.spec.routed().map_or(0, |m| u64::from(m.top_k));
        Ok(run * n_used)
    }

    /// The placement of the file on `machine` at `ctx_max` positions with
    /// prompt calls of up to `ubatch` positions under the placement's `levers`, every routed expert on the host and the PLE
    /// table where [`PlanInputs::room`] says ([`PlanInputs::plan_with`] under
    /// [`Experts::Host`]).
    pub fn plan<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
    ) -> Result<Plan<'a>, PlaceError> {
        self.plan_with(machine, (ctx_max, ubatch), levers, Experts::Host)
    }

    /// The placement of the file on `machine` at `ctx_max` positions under
    /// the placement's `levers`, the routed experts where `experts` says and
    /// the PLE table where [`PlanInputs::room`] says
    /// ([`placement::row_table_tier`]); refused past [`KERNEL_POSITIONS`],
    /// when it cannot be built, or when it breaks an invariant; a machine
    /// whose stage card reserves bytes for an MTP draft ([`MTP_RESERVE`]) is
    /// refused by name, as is a tier machine under [`Experts::Host`]. A card
    /// plan whose budget leaves no expert on the card is the [`Experts::Host`]
    /// plan of the same levers.
    pub fn plan_with<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        experts: Experts,
    ) -> Result<Plan<'a>, PlaceError> {
        check_shape(ctx_max, ubatch)?;
        check_draft_reserve(machine, None)?;
        let graphs = self.graphs_bytes(machine, (1, false), ctx_max)?;
        let plan = self.ringed(ubatch, 0, |ring| {
            let mut plan = self.target(
                machine,
                (ctx_max, ubatch),
                levers,
                experts,
                Beside::reserve(graphs + ring),
            )?;
            Self::grow_graphs(&mut plan, graphs)?;
            Ok(plan)
        })?;
        checked_beside(plan, graphs).map_err(PlaceError::Broken)
    }

    /// A node assignment lowered into the loaded map. Counts are global id
    /// ranges in node order; node zero's card keeps only its assigned prefix.
    /// Each tier opens its file-backed range against its own host room.
    pub fn plan_nodes<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        owned: &[u64],
    ) -> Result<Plan<'a>, PlaceError> {
        check_shape(ctx_max, ubatch)?;
        check_draft_reserve(machine, None)?;
        let plan = placement::plan_in_pool(machine, levers, |levers| {
            let mut plan = placement::nodes::loaded_routed(
                &self.model,
                machine,
                ctx_max,
                &self.kv,
                levers,
                routed_rule(PROGRAM),
                0,
                Some(owned),
            )?;
            let room = plan.plan_at(&self.room);
            let floor = 2 * self.seq_state_bytes(ctx_max, None);
            let page = os::page_bytes().map_err(|e| PlacementError::Host(e.to_string()))?;
            self.place_rows(&mut plan, room, floor, ubatch, page)?;
            plan.host.step_slots(1, placement::STEP_PORT_COLUMNS)?;
            placement::expert_nvme_tier(&mut plan, room, self.arena)?;
            Ok(plan)
        })
        .map_err(tier_host)?;
        checked(plan).map_err(PlaceError::Broken)
    }

    /// [`PlanInputs::plan_with`] for a load that serves `slots` resident
    /// sequences ([`GpuModel::add_slots`](bloomery_gpu::model::Slots)): every
    /// per-load sequence term ([`PlanInputs::seq_terms`]) — the positional
    /// rows at the load's context and the fixed recurrent, conv and PLE terms
    /// ([`KvLayout::layer_bytes`]), and the bytes a sequence holds beside its
    /// stores ([`slot_resident_bytes`]) — counts them all, the bytes beside the
    /// stores reserved out of the expert budget before it fills so a card the
    /// plan saturates holds them too, so a card that cannot hold them is
    /// refused as [`PlanInputs::plan_with`] refuses it. The live sequence's
    /// bytes beside its stores are the load's own (its arenas' rows and its
    /// lane word), so the card's kv class is [`SeqTerms::plan_kv`]. One slot
    /// is [`PlanInputs::plan_with`] itself; zero is refused by name.
    pub fn plan_with_slots<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        experts: Experts,
        slots: usize,
    ) -> Result<Plan<'a>, PlaceError> {
        if slots == 1 {
            return self.plan_with(machine, (ctx_max, ubatch), levers, experts);
        }
        check_shape(ctx_max, ubatch)?;
        if slots == 0 {
            return Err(PlaceError::Slots { slots });
        }
        check_draft_reserve(machine, None)?;
        let terms = self.seq_terms(None);
        let rows = terms.plan_beside(slots as u64);
        let kv = terms.slots_of(slots as u64);
        let heads = self.pass_heads_bytes(machine, slots, false)?;
        let graphs = self.graphs_bytes(machine, (slots, false), ctx_max)?;
        let plan = self.ringed(ubatch, 0, |ring| {
            let mut plan = self.target_of(
                machine,
                (ctx_max, ubatch),
                levers,
                experts,
                Beside::reserve(rows + heads + graphs + ring).slots(slots),
                &kv,
            )?;
            // The bytes a sequence holds beside its stores ride the card's kv
            // class, the passes' heads its prompt term and the load's graphs its
            // graphs term, out of the budget reserved above, so
            // [`Plan::violations`] holds the card's bound against them.
            plan.cards[0].grow_kv(rows);
            plan.cards[0].grow_prompt(heads);
            Self::refuse_heads(&plan, heads)?;
            Self::grow_graphs(&mut plan, graphs)?;
            Ok(plan)
        })?;
        checked_beside(plan, heads + graphs).map_err(PlaceError::Broken)
    }

    /// The heads a load of `slots` resident sequences makes after it opened, `drafted` when it
    /// verifies a draft's rows ([`row_heads`]; Body38's rows share one head a pass): with several
    /// slots, a head of every row count up to [`PASS_ROWS`], the widest pass of the busy slots'
    /// rows (a plain load's rounds reach fewer, a slot a row; its plan carries no draft input, so
    /// a lookup draft's windows are held by the same bound); with one drafted slot its verify
    /// passes' heads of 2 to [`DELTA_VERIFY_ROWS`] rows; none for one plain slot. Body38's final
    /// norm is the hyper-connection head's mix, which writes no normed rows of its own.
    pub fn pass_heads(&self, slots: usize, drafted: bool) -> Result<Parts, PlaceError> {
        let rows = match (slots, drafted) {
            (0 | 1, false) => return Ok(Parts::default()),
            (0 | 1, true) => 2..=DELTA_VERIFY_ROWS,
            _ => 1..=PASS_ROWS,
        };
        Ok(model_row_heads(&self.model, false, HeadLayout::One, rows)?)
    }

    /// [`PlanInputs::pass_heads`]'s card bytes on `machine`'s stage card: the term its plan
    /// reserves before the experts and counts in the card's prompt term. The one value a gate
    /// holds a plan's prompt term and its budget arithmetic to.
    pub fn pass_heads_bytes(
        &self,
        machine: &Machine,
        slots: usize,
        drafted: bool,
    ) -> Result<u64, PlaceError> {
        let Some(card) = machine.cards.first() else {
            return Ok(0);
        };
        Ok(self
            .pass_heads(slots, drafted)?
            .card_bytes(card.granule_bytes))
    }

    /// Refused by name ([`PlaceError::PassHeadsOver`]) when the passes' heads, `heads` bytes
    /// counted in stage card 0's prompt term, do not fit beside its other terms under its usable
    /// bytes less its margin.
    fn refuse_heads(plan: &Plan<'_>, heads: u64) -> Result<(), PlaceError> {
        let (Some(card), Some(t)) = (plan.machine.cards.first(), plan.cards.first()) else {
            return Ok(());
        };
        let limit = plan.usable_bytes(card).saturating_sub(card.margin_bytes);
        place_hybrid::refuse_reserve(
            card,
            t.bytes() - heads,
            limit,
            heads,
            |card, heads, left, short| PlaceError::PassHeadsOver {
                card,
                heads,
                left,
                short,
            },
        )
    }

    /// The device bytes the graphs a load of `slots` slots of `ctx` positions, `drafted` or not,
    /// captures under [`PlanInputs::captures`] keep on `machine`'s stage card
    /// ([`LoadCaptures::card_bytes`](crate::placement::graphs::LoadCaptures::card_bytes) at the
    /// program's nodes a graph): the term the plan of that shape reserves before the experts and
    /// counts in the card's graphs term. 0 for a load that captures nothing past its reading, and
    /// on a machine of no card.
    ///
    /// # Errors
    ///
    /// [`PlaceError::GraphNodes`] for captures of a program with no count of its graphs' nodes;
    /// the rounds' refusal ([`PlacementError::Rounds`]).
    pub fn graphs_bytes(
        &self,
        machine: &Machine,
        (slots, drafted): (usize, bool),
        ctx: u64,
    ) -> Result<u64, PlaceError> {
        let (Some(card), Some(rule)) = (machine.cards.first(), self.captures) else {
            return Ok(0);
        };
        let captures = rule.of(slots, drafted, usize::try_from(ctx).unwrap_or(usize::MAX));
        if captures.captures_none()? {
            return Ok(0);
        }
        let nodes = match program_of(self.spec.arch) {
            Some(Program::Qwen38Body) => GraphNodes {
                pass: PASS_LAYER_NODES * self.spec.layers.len() as u64,
                walk: WALK_NODES,
            },
            other => {
                return Err(PlaceError::GraphNodes {
                    program: other.map_or("unknown", Program::name),
                });
            }
        };
        Ok(captures.card_bytes(nodes, card.granule_bytes)?)
    }

    /// `graphs` bytes ([`PlanInputs::graphs_bytes`]) grown into `plan`'s stage card's graphs term,
    /// refused by name ([`PlaceError::GraphsOver`]) when they do not fit beside its other terms
    /// under its usable bytes less its margin. Nothing for no bytes, so a plan whose load captures
    /// nothing is the plan without the term.
    fn grow_graphs(plan: &mut Plan<'_>, graphs: u64) -> Result<(), PlaceError> {
        if graphs == 0 {
            return Ok(());
        }
        let (Some(card), Some(t)) = (plan.machine.cards.first(), plan.cards.first_mut()) else {
            return Ok(());
        };
        t.grow_graphs(graphs);
        let limit = plan.usable_bytes(card).saturating_sub(card.margin_bytes);
        place_hybrid::refuse_reserve(
            card,
            plan.cards[0].bytes() - graphs,
            limit,
            graphs,
            |card, graphs, left, short| PlaceError::GraphsOver {
                card,
                graphs,
                left,
                short,
            },
        )
    }

    /// What one resident sequence of a load of the file holds on its card
    /// ([`SeqTerms`]): its stores over the file's layers ([`KvLayout`]), the
    /// MTP draft's store on a load that carries `mtp`, and the bytes it holds
    /// beside them ([`slot_resident_bytes`]) and its delta replay table.
    #[must_use]
    pub fn seq_terms<'a>(&'a self, mtp: Option<&'a MtpInputs>) -> SeqTerms<'a> {
        let replay = self
            .kv
            .kinds
            .iter()
            .filter(|&&k| k == Kind::DeltaRule)
            .count() as u64
            * self.kv.replay;
        SeqTerms {
            layers: Stores {
                kv: &self.kv,
                count: self.model.layers,
            },
            draft: mtp.map(MtpInputs::stores),
            beside: slot_resident_bytes(&self.spec) + replay,
        }
    }

    /// The most host bytes one saved sequence state of `positions` positions
    /// holds — the prompt cache's entry: every attention layer's positional
    /// bytes and a budget-bounded set of checkpoints ([`KvLayout::state_bytes`]) and, on
    /// a load that carries `mtp`, the draft's store below the same positions,
    /// the step's and the pass's arena rows and one hidden row per saved
    /// inner checkpoint. The engine's own owner is `Body38`'s
    /// `seq38_bytes`; the gate holds the two equal.
    #[must_use]
    pub fn seq_state_bytes(&self, positions: u64, mtp: Option<&MtpInputs>) -> u64 {
        let points = self.kv.checkpoint_price().saved_points(positions);
        let draft = mtp.map_or(0, |m| {
            let point_row = streams(&self.spec) * hidden(&self.spec) * std::mem::size_of::<f32>();
            m.kv.layer_bytes(0, positions) + slot_resident_bytes(&self.spec)
                - runtime::stores::U32_BYTES
                + points * point_row as u64
        });
        self.kv.state_bytes(positions) + draft
    }

    /// The target's plan, unchecked: every routed expert on the host, or the
    /// expert rule over [`routed_rule`]'s layers within each card's budget
    /// less `beside`'s reserve ([`placement::plan_routed_reserving`]) — on a machine
    /// with expert tier cards, the stage cards first and each tier the next
    /// ids after them (plan (b′), [`machine_bp`]); then the PLE table's tier
    /// by the host's room ([`placement::row_table_tier`]), beside the prompt
    /// cache's floor ([`PlanInputs::target_rule_of`]). A tier machine
    /// under [`Experts::Host`] is refused by name ([`PlaceError::TierHost`]):
    /// its tier would hold nothing.
    fn target<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        experts: Experts,
        beside: Beside<'_>,
    ) -> Result<Plan<'a>, PlaceError> {
        let rule = match experts {
            Experts::Host => None,
            Experts::Card => Some(routed_rule(PROGRAM)),
        };
        self.target_rule(machine, (ctx_max, ubatch), levers, rule, beside)
    }

    fn place_rows(
        &self,
        plan: &mut Plan<'_>,
        room: u64,
        floor: u64,
        ubatch: u64,
        page: u64,
    ) -> Result<(), PlacementError> {
        placement::row_table_tier(
            plan,
            room,
            floor,
            runtime::stores::reader_columns(ubatch),
            page,
            self.row_source,
        )
    }

    /// [`PlanInputs::target`] over `kv`'s per-layer bytes instead of the
    /// file's own — the multiplying view a multi-slot plan counts by.
    fn target_of<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        experts: Experts,
        beside: Beside<'_>,
        kv: &dyn KvBytes,
    ) -> Result<Plan<'a>, PlaceError> {
        let rule = match experts {
            Experts::Host => None,
            Experts::Card => Some(routed_rule(PROGRAM)),
        };
        self.target_rule_of(machine, (ctx_max, ubatch), levers, rule, beside, kv)
    }

    /// The target's plan, unchecked, under the card rule `rule` over `kv`'s
    /// per-layer bytes: every routed expert on the host for `None`, else the
    /// expert rule over the layers whose routed stacks `rule` loads within each
    /// card's budget less `reserve` (kept beside the plan under either, so a
    /// unified pool counts it, [`placement::plan_host_routed_reserving`]); then
    /// the PLE table's tier by the host's room ([`placement::row_table_tier`])
    /// beside the prompt cache's floor: two saved sequence states at
    /// `ctx_max` ([`PlanInputs::seq_state_bytes`], the draft's side under
    /// `beside`'s draft) — a function of the context being planned and the file's
    /// layers alone, so it needs no plan to be read first.
    /// On a unified machine the card rule's plan is planned in the pool
    /// ([`placement::plan_in_pool`]): a card share that leaves the host's room
    /// under the NVMe tier's floor is lowered until the floor holds. The
    /// all-host rule puts no routed expert on the card, so a lower card
    /// budget leaves its floor where it is, and it is planned once.
    /// The all-host rule's own refusal of a tier card
    /// ([`PlaceError::TierHost`]) is wrapped to carry the program's lever and
    /// plan.
    fn target_rule_of<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        rule: Option<RoutedRule>,
        beside: Beside<'_>,
        kv: &dyn KvBytes,
    ) -> Result<Plan<'a>, PlaceError> {
        let make = |levers: &PlanLevers| -> Result<Plan<'a>, PlacementError> {
            let mut plan = match rule {
                None => placement::plan_host_routed_reserving(
                    &self.model,
                    machine,
                    ctx_max,
                    kv,
                    levers,
                    beside.reserve,
                )?,
                Some(rule) => placement::plan_routed_reserving(
                    &self.model,
                    machine,
                    ctx_max,
                    kv,
                    levers,
                    rule,
                    beside.reserve,
                )?,
            };
            let floor = 2 * self.seq_state_bytes(ctx_max, beside.mtp);
            let room = plan.plan_at(&self.room);
            // Under `all` the planes hold their bytes on the host, and under `spill` the
            // pages past the plan's floor, out of the room the plan was made at, refused by
            // name where no expert split can make their room
            // ([`PlacementError::KvHostOverHost`]): before the PLE table's
            // tier and the NVMe tier's split read the room, so both see the
            // room the planes already took. The part past the floor is the growth the host
            // experts the split pages yield to ([`Plan::kv_host_planes`]).
            if let Some((bytes, at_floor)) = self.kv_host_charge(
                plan.kv_floor,
                (ctx_max, beside.slots as u64),
                levers.kv_host,
            )? {
                plan.kv_host_planes(bytes, at_floor)?;
            }
            let page = os::page_bytes().map_err(|e| PlacementError::Host(e.to_string()))?;
            self.place_rows(&mut plan, room, floor, ubatch, page)?;
            plan.host.step_slots(
                if beside.mtp.is_some() {
                    beside.slots.saturating_mul(DELTA_VERIFY_ROWS)
                } else {
                    beside.slots
                },
                placement::STEP_PORT_COLUMNS,
            )?;
            placement::expert_nvme_tier(&mut plan, room, self.arena)?;
            Ok(plan)
        };
        let plan = match rule {
            None => make(levers),
            Some(_) => placement::plan_in_pool(machine, levers, make),
        };
        plan.map_err(tier_host)
    }

    /// The target's plan, unchecked, under the card rule `rule`: every
    /// routed expert on the host for `None`, else the expert rule over the
    /// layers whose routed stacks `rule` loads within each card's budget
    /// less `reserve`; then the PLE table's tier by the host's room.
    fn target_rule<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        rule: Option<RoutedRule>,
        beside: Beside<'_>,
    ) -> Result<Plan<'a>, PlaceError> {
        self.target_rule_of(machine, (ctx_max, ubatch), levers, rule, beside, &self.kv)
    }
    /// `levers`, the routed experts by the expert rule over the layers whose
    /// three routed stacks `rule` loads — the card rule of the program that
    /// runs the plan ([`routed_rule`]: [`PROGRAM`]'s, or the qwen35moe body's
    /// for a qwen35moe file) — the rest on the host, a stage card's id prefix
    /// first and each expert tier's next ids after it. Refused as
    /// [`PlanInputs::plan_with`] refuses. A plan with no draft wants no
    /// [`MTP_RESERVE`] row ([`check_draft_reserve`]).
    pub fn plan_rule<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        rule: RoutedRule,
    ) -> Result<Plan<'a>, PlaceError> {
        check_shape(ctx_max, ubatch)?;
        check_draft_reserve(machine, None)?;
        let plan = self.target_rule(
            machine,
            (ctx_max, ubatch),
            levers,
            Some(rule),
            Beside::none(),
        )?;
        checked(plan).map_err(PlaceError::Broken)
    }

    /// [`PlanInputs::plan`] with the MTP draft `mtp` on the machine's one
    /// card: the target's plan as [`PlanInputs::plan`] makes it, the draft's
    /// on its own unbounded card ([`MtpInputs`]), and the card's bound
    /// checked on their sum — the target's granules, cache, scratch and
    /// context, the draft's granules and store, and the head's row map —
    /// against its usable bytes (capped by the card budget) less its margin.
    /// Refused as [`PlanInputs::plan`] refuses, on a machine of other than
    /// one card, and when the draft's plan keeps a routed expert off the
    /// card; every violation of either plan is listed, the card's bound once.
    pub fn plan_mtp<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        mtp: &'a MtpInputs,
    ) -> Result<MtpPlan<'a>, PlaceError> {
        self.plan_mtp_with(machine, (ctx_max, ubatch), levers, mtp, Experts::Host)
    }

    /// [`PlanInputs::plan_mtp`] with the target's routed experts where
    /// `experts` says: under [`Experts::Card`] the target's expert rule
    /// spreads within its card's budget less the draft's card bytes
    /// ([`MtpPlan::draft_card_bytes`]), so the sum keeps the card's bound;
    /// the draft's plan is the same under either. On a machine with an
    /// expert tier card (plan (b′), [`machine_bp`]) the draft's card bytes
    /// are the stage card's named reserve [`MTP_RESERVE`] instead, which the
    /// tier's budget does not see: the stage card's row must be the draft's
    /// [`MtpInputs::card_bytes`], else the plan is refused by name; the
    /// stage card's own bound and headroom then hold the sum, and the tier
    /// plans as without the draft.
    ///
    /// The draft's store walk takes the rows the plan's room allows
    /// ([`MtpPlan::store`], `choose_store_rows`): the larger arena where it
    /// costs the card no expert, else the smaller.
    pub fn plan_mtp_with<'a>(
        &'a self,
        machine: &'a Machine,
        shape: (u64, u64),
        levers: &PlanLevers,
        mtp: &'a MtpInputs,
        experts: Experts,
    ) -> Result<MtpPlan<'a>, PlaceError> {
        choose_store_rows(mtp, machine, |rows| {
            self.plan_mtp_with_rows(machine, shape, levers, mtp, experts, rows)
        })
    }

    /// [`PlanInputs::plan_mtp_with`] with the draft's arena at `rows`.
    fn plan_mtp_with_rows<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        mtp: &'a MtpInputs,
        experts: Experts,
        store: StoreRows,
    ) -> Result<MtpPlan<'a>, PlaceError> {
        check_shape(ctx_max, ubatch)?;
        let [card] = machine.cards.as_slice() else {
            return Err(PlaceError::DraftCards {
                cards: machine.cards.len(),
            });
        };
        let (draft, reserve) = mtp.draft_plan_at(ctx_max, store)?;
        let arena = mtp.arena_bytes_at(store);
        let heads = self.pass_heads_bytes(machine, 1, true)?;
        let graphs = self.graphs_bytes(machine, (1, true), ctx_max)?;
        if !machine.tiers.is_empty() {
            check_draft_reserve(machine, Some(reserve))?;
            let mut plan = self.target(
                machine,
                (ctx_max, ubatch),
                levers,
                experts,
                Beside::draft(heads + graphs, mtp),
            )?;
            plan.cards[0].grow_prompt(heads);
            Self::refuse_heads(&plan, heads)?;
            Self::grow_graphs(&mut plan, graphs)?;
            let broken: Vec<Violation> = plan
                .violations_beside(heads + graphs)
                .into_iter()
                .chain(draft.violations())
                .collect();
            if !broken.is_empty() {
                return Err(PlaceError::Broken(broken));
            }
            return Ok(MtpPlan {
                headroom_bytes: plan.cards[0].headroom_bytes,
                plan,
                draft,
                map_bytes: mtp.map_bytes,
                arena_bytes: arena,
                store,
                store_why: StoreWhy::Asked,
            });
        }
        check_draft_reserve(machine, None)?;
        let plan = self.ringed(ubatch, reserve, |ring| {
            let mut plan = self.target(
                machine,
                (ctx_max, ubatch),
                levers,
                experts,
                Beside::draft(reserve + heads + graphs + ring, mtp),
            )?;
            plan.cards[0].grow_prompt(heads);
            Self::grow_graphs(&mut plan, graphs)?;
            Ok(plan)
        })?;
        let t = &plan.cards[0];
        // The draft's term is the reserve the expert rule spread within, so
        // the bound and the budget count one number. The stage rope rows are
        // the target card's, beside the cache.
        let total =
            t.bytes()
                .checked_add(reserve)
                .ok_or_else(|| PlacementError::CardBytesPastU64 {
                    card: card.name.clone(),
                })?;
        let usable = plan.usable_bytes(card);
        let limit = usable.saturating_sub(card.margin_bytes);
        let mut broken: Vec<Violation> = plan
            .violations_beside(reserve + heads + graphs)
            .into_iter()
            .filter(|v| !matches!(v, Violation::CardOver { .. }))
            .chain(draft.violations())
            .collect();
        if total > limit {
            broken.push(Violation::CardOver {
                card: card.name.clone(),
                total,
                limit,
            });
        }
        if !broken.is_empty() {
            return Err(PlaceError::Broken(broken));
        }
        Ok(MtpPlan {
            headroom_bytes: i128::from(usable) - i128::from(total),
            plan,
            draft,
            map_bytes: mtp.map_bytes,
            arena_bytes: arena,
            store,
            store_why: StoreWhy::Asked,
        })
    }

    /// [`PlanInputs::plan_mtp_with`] for a load that serves `slots` resident
    /// sequences ([`PlanInputs::plan_with_slots`]): the target's and the
    /// draft's per-load sequence terms ([`PlanInputs::seq_terms`]) — their
    /// stores, and the bytes a sequence holds beside them
    /// ([`slot_resident_bytes`]) — count them all, the bytes beside the
    /// stores reserved out of the expert budget before it fills, the sum
    /// keeping the card's bound. The target's kv class and the draft's sum to
    /// [`SeqTerms::plan_kv`]. One slot is [`PlanInputs::plan_mtp_with`]
    /// itself; zero is refused by name.
    pub fn plan_mtp_with_slots<'a>(
        &'a self,
        machine: &'a Machine,
        shape: (u64, u64),
        levers: &PlanLevers,
        mtp: &'a MtpInputs,
        experts: Experts,
        slots: usize,
    ) -> Result<MtpPlan<'a>, PlaceError> {
        choose_store_rows(mtp, machine, |rows| {
            self.plan_mtp_with_slots_rows(machine, shape, levers, mtp, experts, slots, rows)
        })
    }

    /// [`PlanInputs::plan_mtp_with_slots`] with the draft's arena at `rows`.
    #[allow(
        clippy::too_many_arguments,
        reason = "plan_mtp_with_slots's six and the rows (rust-quality R8)"
    )]
    fn plan_mtp_with_slots_rows<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        mtp: &'a MtpInputs,
        experts: Experts,
        slots: usize,
        store: StoreRows,
    ) -> Result<MtpPlan<'a>, PlaceError> {
        if slots == 1 {
            return self.plan_mtp_with_rows(
                machine,
                (ctx_max, ubatch),
                levers,
                mtp,
                experts,
                store,
            );
        }
        check_shape(ctx_max, ubatch)?;
        if slots == 0 {
            return Err(PlaceError::Slots { slots });
        }
        let [card] = machine.cards.as_slice() else {
            return Err(PlaceError::DraftCards {
                cards: machine.cards.len(),
            });
        };
        let (draft, reserve) = mtp.draft_plan_of(ctx_max, slots, store)?;
        let arena = mtp.arena_bytes_at(store);
        let terms = self.seq_terms(Some(mtp));
        let rows = terms.plan_beside(slots as u64);
        let kv = terms.slots_of(slots as u64);
        let heads = self.pass_heads_bytes(machine, slots, true)?;
        let graphs = self.graphs_bytes(machine, (slots, true), ctx_max)?;
        if !machine.tiers.is_empty() {
            check_draft_reserve(machine, Some(reserve))?;
            let mut plan = self.target_of(
                machine,
                (ctx_max, ubatch),
                levers,
                experts,
                Beside::draft(rows + heads + graphs, mtp).slots(slots),
                &kv,
            )?;
            plan.cards[0].grow_kv(rows);
            plan.cards[0].grow_prompt(heads);
            Self::refuse_heads(&plan, heads)?;
            Self::grow_graphs(&mut plan, graphs)?;
            let broken: Vec<Violation> = plan
                .violations_beside(heads + graphs)
                .into_iter()
                .chain(draft.violations())
                .collect();
            if !broken.is_empty() {
                return Err(PlaceError::Broken(broken));
            }
            return Ok(MtpPlan {
                headroom_bytes: plan.cards[0].headroom_bytes,
                plan,
                draft,
                map_bytes: mtp.map_bytes,
                arena_bytes: arena,
                store,
                store_why: StoreWhy::Asked,
            });
        }
        check_draft_reserve(machine, None)?;
        let plan = self.ringed(ubatch, reserve, |ring| {
            let mut plan = self.target_of(
                machine,
                (ctx_max, ubatch),
                levers,
                experts,
                Beside::draft(reserve + rows + heads + graphs + ring, mtp).slots(slots),
                &kv,
            )?;
            plan.cards[0].grow_kv(rows);
            plan.cards[0].grow_prompt(heads);
            Self::grow_graphs(&mut plan, graphs)?;
            Ok(plan)
        })?;
        let t = &plan.cards[0];
        // As in [`PlanInputs::plan_mtp_with`]: the draft's term is the
        // reserve the expert rule spread within, and the stage rope rows are
        // the target card's.
        let total =
            t.bytes()
                .checked_add(reserve)
                .ok_or_else(|| PlacementError::CardBytesPastU64 {
                    card: card.name.clone(),
                })?;
        let usable = plan.usable_bytes(card);
        let limit = usable.saturating_sub(card.margin_bytes);
        let mut broken: Vec<Violation> = plan
            .violations_beside(reserve + heads + graphs)
            .into_iter()
            .filter(|v| !matches!(v, Violation::CardOver { .. }))
            .chain(draft.violations())
            .collect();
        if total > limit {
            broken.push(Violation::CardOver {
                card: card.name.clone(),
                total,
                limit,
            });
        }
        if !broken.is_empty() {
            return Err(PlaceError::Broken(broken));
        }
        Ok(MtpPlan {
            headroom_bytes: i128::from(usable) - i128::from(total),
            plan,
            draft,
            map_bytes: mtp.map_bytes,
            arena_bytes: arena,
            store,
            store_why: StoreWhy::Asked,
        })
    }

    /// The target's plan of `slots` resident sequences on `machine` at
    /// `ctx_max` positions under `levers` and `experts`:
    /// [`PlanInputs::plan_with_slots`], or with the MTP draft `mtp` beside it
    /// [`PlanInputs::plan_mtp_with_slots`]'s target plan. Refused as they
    /// refuse.
    pub fn plan_target<'a>(
        &'a self,
        machine: &'a Machine,
        (ctx_max, ubatch): (u64, u64),
        levers: &PlanLevers,
        experts: Experts,
        mtp: Option<&'a MtpInputs>,
        slots: usize,
    ) -> Result<Plan<'a>, PlaceError> {
        match mtp {
            None => self.plan_with_slots(machine, (ctx_max, ubatch), levers, experts, slots),
            Some(mi) => Ok(self
                .plan_mtp_with_slots(machine, (ctx_max, ubatch), levers, mi, experts, slots)?
                .plan),
        }
    }
}

/// The slots a half of the expert stream's ring a Qwen3.8 load that streams reserves before its
/// experts ([`place_hybrid::plan_ring_last`]'s floor). It holds the most host experts the stream
/// rule takes a layer of a full ubatch at the balance cut over 512 routed experts at top-10, with
/// room to spare: a larger half streams no more, a smaller one leaves them in the host union.
pub const RING_FLOOR_HALF: u64 = 64;

/// Whether a load of `plan` runs the expert stream's ring (`BLOOMERY_XSTREAM=split`) on its stage
/// card: its machine sets the lane's staging aside ([`workstation::reserve_stream_staging`], which a
/// seat does for a load whose prompt calls stream), the plan leaves a routed expert on the host
/// ([`workstation::plan_streams`]), and the stage card hangs no expert tier (the ring serves the
/// stage card of a load with none).
#[must_use]
pub fn plan_rings(plan: &Plan<'_>) -> bool {
    plan.machine
        .host()
        .reserves
        .iter()
        .any(|(n, _)| n == workstation::XSTREAM_STAGING_RESERVE)
        && workstation::plan_streams(plan)
        && plan.machine.tiers.is_empty()
        && plan.machine.cards.len() == 1
}

/// The card bytes of a ring of `half` slots a half over slots of `slot` bytes
/// ([`place_hybrid::ring_slot_bytes`]) beside the ring pass's route of `slots` routed slots
/// ([`place_hybrid::ring_route_bytes`]): the one formula of the ring term, which the body holds the
/// ring it makes to.
#[must_use]
pub fn ring_bytes_at(slot: u64, slots: u64, half: u64) -> u64 {
    place_hybrid::ring_halves_bytes(slot, half)
        + place_hybrid::ring_route_bytes(slots as usize, half as usize)
}

/// The card bytes `plan`'s ring term leaves the stream's ring buffers (the two halves), the cap the
/// body gives the ring: the term less the pass's route ([`place_hybrid::ring_route_bytes`], over
/// the half the term names). 0 for a plan that streams ([`plan_rings`]) and counts no ring (no room
/// past the margin), `None` for a plan whose load does not stream.
#[must_use]
pub fn ring_cap_bytes(plan: &Plan<'_>, ubatch: u64, inputs: &PlanInputs) -> Option<u64> {
    if !plan_rings(plan) {
        return None;
    }
    let t = &plan.cards[0];
    let slots = inputs.ring_slots(&plan.machine.cards[0], ubatch).ok()?;
    Some(place_hybrid::ring_room_cap(
        t.ring_bytes,
        place_hybrid::ring_route_bytes(slots as usize, t.ring_half as usize),
    ))
}

fn check_shape(ctx_max: u64, ubatch: u64) -> Result<(), PlaceError> {
    if ctx_max == 0 || ctx_max > KERNEL_POSITIONS {
        return Err(PlaceError::Positions { ctx_max });
    }
    if ubatch == 0 || ubatch > ctx_max.min(UBATCH_PLANNED) {
        return Err(PlaceError::Ubatch { ctx_max, ubatch });
    }
    Ok(())
}

/// A draft plan's card terms: its granules (dense, experts, rounding), its
/// store, and the head's row map.
fn draft_card_bytes(d: &placement::CardTotals, map_bytes: u64) -> u64 {
    d.dense_bytes + d.expert_bytes + d.rounding_bytes + d.kv_bytes + map_bytes
}

/// Card bytes the MTP draft's program arena holds at a vocabulary of `vocab`
/// and a store walk of `rows` rows [derived: the arena `MtpArena::new` allocates
/// for eight rows — its input record, one word and a store walk's `rows` ids;
/// the hidden
/// rows in and the last row's own copy 2 · (81,920 + 10,240) f32; the
/// embedding, the mix and sub-layer outputs and the shared expert's rows, 7 ·
/// 20,480 f32; the input pack 163,840 f32; the streams 81,920 f32; the mix
/// scratch 94,880 f32 (the normed streams 81,920, the down's dots 10,240, the
/// inject's 128, the bottleneck 2,560, the weights 32); the query rows with
/// their gates 98,304 f32; the keys and values 2 · 4,096 f32; the attention
/// rows 2 · 49,152 f32; the dense flash's partials 49,536 f32 a segment, 80 of
/// them a row's head — `MTP_FLASH_SEGMENTS` below, `flash_gqa::SEGMENTS`
/// restated, the gpu crate the model crate does not read;
/// the router's buffers 8,288 f32 and 89 u32; the routed slots 80 u32 and the
/// identity map 512 u32; the routed rows 3 · 51,200 and their down 204,800 f32;
/// the head's input and logits' rows 20,480 f32 each; the head's logits 8 ·
/// `vocab` f32; the readback 18 u32, its ticket count, the stand-in map word
/// and the chain's 10 words; the taps none (the engine's walk arms none) —
/// 1,212,160 + 8 · `vocab` f32 and 728 u32 beside the input record; then the
/// store walk's arena for `rows` rows ([`mtp_store_words`]) — four bytes a
/// value].
///
/// A load whose arena differs from this count is refused by name
/// (`Mtp38::arm`), so a restated constant here that drifts from the gpu
/// crate's (`MTP_STORE_ROWS_LEAST`, `MTP_STORE_ROWS_MOST`,
/// `MTP_FLASH_SEGMENTS`, `GEMM_BN`) fails the load.
///
/// [`MtpArena::new`]: bloomery_gpu::arch::qwen3moe::Mtp38
/// Card bytes the MTP draft's program arena holds for `draft` at a store walk
/// of `rows` rows: the exact allocation of `MtpArena::new` for the draft's
/// geometry, four bytes a word.
#[must_use]
pub fn mtp_arena_bytes_of(draft: &MtpDraft, rows: u64) -> u64 {
    let streams = draft.hc.map_or(4, |h| u64::from(h.streams));
    let rank = draft
        .hc
        .and_then(|h| match h.kind {
            models::HcKind::Gated { rank } => Some(u64::from(rank)),
            _ => None,
        })
        .unwrap_or(320);
    let (n_head, n_kv, head) = match &draft.layer.mixer {
        Mixer::Gqa(g) => (
            u64::from(g.heads),
            u64::from(g.kv_heads),
            u64::from(g.head_dim),
        ),
        _ => (24, 2, 256),
    };
    let (experts, n_used, ff) = match &draft.layer.ffn {
        Ffn::Moe(m) => (
            u64::from(m.experts),
            u64::from(m.top_k),
            u64::from(m.expert_ff),
        ),
        Ffn::Dense { .. } => (512, 10, 640),
    };
    mtp_arena_bytes_for(
        MtpArenaShape {
            hidden: u64::from(draft.hidden),
            streams,
            rank,
            n_head,
            kv: n_kv * head,
            head,
            experts,
            n_used,
            ff,
            vocab: u64::from(draft.vocab),
        },
        rows,
    )
}

#[derive(Clone, Copy)]
struct MtpArenaShape {
    hidden: u64,
    streams: u64,
    rank: u64,
    n_head: u64,
    kv: u64,
    head: u64,
    experts: u64,
    n_used: u64,
    ff: u64,
    vocab: u64,
}

const fn q8_row_words(cols: u64, k: u64) -> u64 {
    20 * cols * k.div_ceil(64)
}

const fn mtp_arena_bytes_for(s: MtpArenaShape, rows: u64) -> u64 {
    let r = MTP_HEAD_ROWS;
    let h = s.hidden;
    let wide = s.streams * h;
    let attn = s.n_head * s.head;
    let hc_narrow = r * (wide + s.rank * s.streams + s.streams * s.streams + s.rank + s.streams);
    let route_f32 = r * ((s.experts + 1) + s.experts + (s.n_used + 1));
    let fixed_f32 = (r + 1) * wide
        + 7 * r * h
        + r * 2 * wide
        + r * wide
        + hc_narrow
        + r * 2 * attn
        + r * 2 * s.kv
        + 3 * r * attn
        + 3 * r * s.n_used * s.ff
        + r * s.n_used * h
        + 3 * r * s.ff
        + route_f32;
    let flash_partials = r * s.n_head * (s.head + 2) * MTP_FLASH_SEGMENTS;
    let fixed_u32 =
        1 + r + r + r * s.n_used + s.experts + (2 * r + 2) + 1 + 1 + 10 + r * (s.n_used + 1) + 1;
    let hc_wide = wide
        + q8_row_words(1, wide)
        + (s.rank + s.streams)
        + s.rank
        + s.rank / 2
        + 1
        + q8_row_words(1, s.rank)
        + wide
        + s.streams;
    let store_per_row = wide
        + h
        + 2
        + 2 * wide
        + q8_row_words(s.streams, 2 * h)
        + wide
        + hc_wide
        + h
        + q8_row_words(1, h)
        + 2 * s.kv;
    let store_words =
        store_per_row * rows + route_table_words(s.streams * rows) + route_table_words(rows);
    4 * (fixed_f32 + r * s.vocab + flash_partials + fixed_u32 + 1 + rows + store_words)
}

#[must_use]
pub fn mtp_arena_bytes(vocab: u64, rows: u64) -> u64 {
    mtp_arena_bytes_for(
        MtpArenaShape {
            hidden: 2560,
            streams: 4,
            rank: 320,
            n_head: 24,
            kv: 512,
            head: 256,
            experts: 512,
            n_used: 10,
            ff: 640,
            vocab,
        },
        rows,
    )
}

/// Words of a one-expert route table for `slots` slots (`GemmRoute::new`):
/// the slot list and the all-zero ids, `slots` each, the tiles (`2 · (slots /
/// GEMM_BN + 1)` words, an expert's most) and the tile and refusal counts.
const fn route_table_words(slots: u64) -> u64 {
    2 * slots + 2 * (slots / GEMM_BN + 1) + 2
}

/// The GEMM's slot tile, `gemm::GEMM_BN` restated.
const GEMM_BN: u64 = 64;

/// The widths of the draft's store walk a plan chooses between: the rows of
/// the arena it runs in, the columns of its GEMMs. The prompt's rows are
/// walked in runs of this many, so the wider walk launches an eighth of the
/// walks; its arena is 141,399,832 B larger ([`mtp_arena_bytes`]).
/// `MTP_STORE_ROWS_LEAST` and `MTP_STORE_ROWS_MOST` of the gpu crate,
/// restated; `gate_qwen4exp_mtp`'s arena clause holds them equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreRows {
    /// 64 rows: the arena a plan keeps when the wider one costs it a card
    /// expert or the plan.
    Least,
    /// 512 rows: the arena a plan takes when it has the room.
    Most,
}

impl StoreRows {
    /// The rows of the store walk's arena.
    #[must_use]
    pub const fn rows(self) -> u64 {
        match self {
            StoreRows::Least => 64,
            StoreRows::Most => 512,
        }
    }
}

/// Why a plan holds the store walk's rows it holds ([`MtpPlan::store`]),
/// printed with the plan (`record::PLAN38`'s `mtp_rows_why`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreWhy {
    /// [`StoreRows::Most`]: the plan with the larger arena holds and keeps
    /// every card expert the plan with the smaller one keeps.
    Room,
    /// [`StoreRows::Least`]: the larger arena leaves the card `experts` fewer
    /// routed experts.
    Displaces { experts: u64 },
    /// [`StoreRows::Least`]: the plan with the larger arena is refused (the
    /// card's bound).
    Short,
    /// [`StoreRows::Least`]: a plan (b′) machine's stage card holds the
    /// draft's bytes as the caller's reserve row, which names the arena.
    Reserve,
    /// The inputs named the rows ([`MtpInputs::asking`]).
    Asked,
}

impl StoreWhy {
    /// The word the plan's record prints.
    #[must_use]
    pub fn word(self) -> String {
        match self {
            StoreWhy::Room => "room".to_string(),
            StoreWhy::Displaces { experts } => format!("displaces:{experts}"),
            StoreWhy::Short => "short".to_string(),
            StoreWhy::Reserve => "reserve".to_string(),
            StoreWhy::Asked => "asked".to_string(),
        }
    }
}

/// The decode flash's segments a row of the MTP program's arena holds
/// partials for: `flash_gqa::SEGMENTS` restated, the model crate not reading
/// the gpu crate's. `gate_qwen4exp_mtp`'s arena clause holds the two equal.
const MTP_FLASH_SEGMENTS: u64 = 80;

/// The most rows one walk of the draft takes, the head's activation's
/// columns: `MTP_ROWS` restated, the model crate not reading the gpu crate's.
const MTP_HEAD_ROWS: u64 = 8;

/// Card bytes the borrowed head's walk adds to the program's arena beside
/// [`mtp_arena_bytes`]: 0 for a Q8_0 or BF16 head, whose projection reads the
/// f32 rows; for any other the head's input rows quantized to q8_1; and for the full head
/// of a [`BorrowedHead::Site`](mtp::BorrowedHead::Site) type the dense matmul's
/// one-expert ids, a u32 a column, and the column-major logits it writes past one
/// row, `MTP_HEAD_ROWS · vocab` f32, which a row list's launch writes row-major itself. [derived: `Q8Act::with_k`
/// at `MTP_HEAD_ROWS` columns of `hidden` values — per column, at n_sb =
/// hidden/256 super-blocks, q3 `64 · ⌈n_sb/2⌉` u64, q4 `256 · ⌈n_sb/4⌉`
/// u32, q6 `128 · ⌈n_sb/2⌉` u32, s8 `8 · n_sb` i32 and d8 `2 · n_sb` f32,
/// `tensor::Q8Act`'s layout — at the file's hidden 2,560 (n_sb 10): 2,560 +
/// 3,072 + 2,560 + 320 + 80 = 8,592 B a column, 68,736 B the eight.]
///
/// [`MtpArena::new`]: bloomery_gpu::arch::qwen3moe::Mtp38
#[must_use]
pub fn mtp_head_bytes(head: mtp::BorrowedHead, rows: &HeadSet, (hidden, vocab): (u64, u64)) -> u64 {
    let act = || crate::placement::kernels::q8_act_bytes(MTP_HEAD_ROWS, hidden);
    match head {
        mtp::BorrowedHead::Q8_0 | mtp::BorrowedHead::Bf16 => 0,
        mtp::BorrowedHead::Q6K => act(),
        mtp::BorrowedHead::Site(_) => match rows {
            HeadSet::List { .. } => act(),
            HeadSet::Full => act() + 4 * MTP_HEAD_ROWS * (1 + vocab),
        },
    }
}

/// A qwen4exp plan with its MTP draft ([`PlanInputs::plan_mtp`]).
#[derive(Debug)]
pub struct MtpPlan<'a> {
    /// The target's plan — under [`Experts::Host`] [`PlanInputs::plan`]'s
    /// bit for bit, under [`Experts::Card`] its expert rule within the card's
    /// budget less the draft's card bytes: its card totals and headroom are
    /// the target's alone — on a plan (b′) machine the stage card's
    /// [`MTP_RESERVE`] row is the draft's bytes, so that card's reserve and
    /// headroom count them.
    pub plan: Plan<'a>,
    /// The draft's plan on [`MtpInputs::machine`]: its tensors' rows, its
    /// routed experts (every one on the card), its granules in its own heap
    /// and its store (`cards[0].kv_bytes`).
    pub draft: Plan<'a>,
    /// The head's row → id map, one `u32` a vocabulary id whatever the head.
    pub map_bytes: u64,
    /// The draft program's arena ([`MtpInputs::arena_bytes`]: at the
    /// draft's vocabulary, with its borrowed head's activation), counted
    /// beside the draft's card bytes; the load's `Mtp38::arm` holds the arena
    /// it allocates to it.
    pub arena_bytes: u64,
    /// The rows of the draft's store walk the arena holds ([`StoreRows`]),
    /// which `arena_bytes` counts; the load's `Mtp38::arm` allocates the
    /// arena for them.
    pub store: StoreRows,
    /// Why the plan holds those rows.
    pub store_why: StoreWhy,
    /// The card's usable bytes (capped by the card budget) less the target's
    /// and the draft's card terms; the margin is inside it.
    pub headroom_bytes: i128,
}

impl MtpPlan<'_> {
    /// Bytes the draft adds to the card: its granules, its store and the
    /// head's row map.
    #[must_use]
    pub fn draft_card_bytes(&self) -> u64 {
        draft_card_bytes(&self.draft.cards[0], self.map_bytes)
    }

    /// Device bytes the draft's tensors hold, the allocator's rounding
    /// excluded: what its load's uploads sum to (the borrowed matrices are
    /// the target's).
    #[must_use]
    pub fn draft_resident_bytes(&self) -> u64 {
        let d = &self.draft.cards[0];
        d.dense_bytes + d.expert_bytes
    }
}

/// The most positions a qwen4exp ubatch walk takes, and the size a load runs
/// with its ubatch lever unset: the default [`machine`]'s `ubatch`.
pub const UBATCH_PLANNED: u64 = 4096;

/// Card bytes a position of a qwen4exp ubatch walk's arena holds past the
/// walk's room ([`walk_room_bytes`]): the rows one part of a layer leaves for
/// another [derived: the embedding rows 10,240; the positions and live key
/// counts 8; the F32 and the BF16 stream buffers 61,440; the mix's and the
/// sub-layer's outputs 20,480; the PLE table's rows, decoded and as read
/// (9 bytes a 16 values), 11,680; the card's places 40; the feed-forward
/// block's input and the shared expert's output 20,480]. The arena's own
/// allocation is held to it (`crates/gpu/src/arch/qwen3moe/scratch38.rs`'s
/// `Arena38::wide`).
// PIN(2026-10-29): 497,888 (was 496,448): the PLE site's NVFP4 planes, 1,440 B a position.
// PIN(2026-10-30): 477,408 (was 497,888): the stream buffer the walk carries in BF16 holds a
// halfword a value, 4 · 2,560 · 2 = 20,480 B a position less.
// PIN(2027-01-01): 124,368 (was 477,408): the mixer's, the PLE site's and the shared expert's
// intermediates take turns in the walk's room, 24,576 + 131,840 + 55,808 + 133,136 + 7,680 =
// 353,040 B a position less.
pub const UBATCH_ARENA_TOKEN_BYTES: u64 = 124_368;

/// Card bytes a position of a qwen4exp ubatch walk's front takes of the
/// walk's room [derived, the largest of the sets that take turns in it from
/// its start: the mixer's output rows with a delta layer's intermediates,
/// 24,576 + 131,840 (the q·k·v channels and their conv 40,960 each, `z` and
/// the output rows 24,576 each, the joined β·α 384, β and decay 192 each).
/// The others: the output rows with a selecting layer's intermediates
/// 24,576 + 55,808; the PLE site's projections and gates 133,136; the wide
/// mixes' 98,340 (the normed streams and the up's rows 40,960 each, their
/// activations 12,800, the down's and inject's dots 1,296, the bottleneck
/// 1,280 with its BF16 pairs 640, refusal 4 and activations 400); the shared
/// expert's gate, up and SwiGLU 7,680].
pub const WALK_ROOM_TOKEN_BYTES: u64 = 156_416;

/// Card bytes of a qwen4exp ubatch walk's room whatever its size [derived, an
/// upper bound: a delta layer's chunk records past the q·k·v rows of a walk
/// of up to five positions, at most 174,084 B, one position's: two chunks'
/// 215,044 B less its rows' 40,960; and the alignment of a set's views, at
/// most 255 B each of at most twenty-five; 180,459 B, rounded up to 180 KiB].
pub const WALK_ROOM_FIXED_BYTES: u64 = 180 << 10;

/// Card bytes a qwen4exp ubatch walk holds a position [derived: the ubatch
/// arena's, [`UBATCH_ARENA_TOKEN_BYTES`]; the room its sets of intermediates
/// take turns in, [`WALK_ROOM_TOKEN_BYTES`]; the walk's own buffers,
/// 624.125 B — the wide mixes' combine weights 16, the indexer keys, the
/// slots and the one-expert table; the record's id word and the host sums
/// (10,244 B); rounded up].
// PIN(2026-10-24): the HC bottleneck adds 320 BF16 values and one refusal word per column, 644 B.
// PIN(2026-10-25): 644,345 (was 668,921): the prefill flash stores the selecting layer's rows
// under their gate, so the arena holds no flash rows, 6,144 f32 a position.
// PIN(2026-10-28): 617,337 (was 644,345): the arena holds no query rows (6,144 f32), no
// separate β and α rows (96 f32) and no one-row indexer queries (512 f32) a position.
// PIN(2026-11-01): 109,209 (was 120,889): the activations' quantized forms are the file's
// ([`Stack::act_token_bytes`]), counted beside this.
// PIN(2027-01-01): 291,653 (was 586,617): the arena's sets and the wide mixes' scratch, 353,040 +
// 98,340 B a position, take turns in a room of 156,416.
pub const UBATCH_TOKEN_BYTES: u64 = UBATCH_ARENA_TOKEN_BYTES + WALK_ROOM_TOKEN_BYTES + 10_869;

/// Card bytes a qwen4exp ubatch walk's selection holds for one run of its
/// selecting rows, at the most: the walk takes up to as many rows a run as
/// these bytes hold at the selection's bytes a row (its query heads, scores,
/// list and length: 4 B each of 512, `⌈ctx / 4⌉`, 2,051 and 1), in whole
/// groups of eight rows and at least one group
/// (`crates/gpu/src/arch/qwen3moe/scratch38.rs`'s `select_run`).
// PIN(2027-01-01): 24,000,000 (was 22,000,000, 152 rows at 131,072 positions): 168 rows of 141,328 B,
// 23,743,104 B, whose 336 attention blocks fill two waves of a 170-SM card that 304 left 36 SMs short of.
pub const SELECT_RUN_BYTES: u64 = 24_000_000;

/// Card bytes a qwen4exp ubatch walk holds whatever its size, at a cache of
/// up to 2,000,000 positions [derived, an upper bound: the router's buffers
/// for 2,048 tokens, 8,577,028 B; the eight-column mix scratch, 379,520 B;
/// the selection's run, at most [`SELECT_RUN_BYTES`] (the least run, eight
/// rows, holds 16,082,048 B at 2,000,000); the walk's room past its
/// positions', [`WALK_ROOM_FIXED_BYTES`]; 33,140,868 B, rounded up to 32 MiB]. A load whose ubatch arena passes it refuses the arena by name.
pub const UBATCH_FIXED_BYTES: u64 = 32 << 20;

/// The card bytes a position of a qwen4exp ubatch walk holds in the q8
/// blocks of 32 of its model-width, attention-width and SwiGLU rows
/// [derived: 2,560, 6,144 and 640 values at 1.25 B, 3,200, 7,680 and 800 B]:
/// what a machine built from a layer count alone counts for the quantized
/// forms its dense sites read ([`Stack`]), every row's q8 blocks of 32 and no
/// q8_1 form.
pub const Q8_BLOCKS32_TOKEN_BYTES: u64 = 3_200 + 7_680 + 800;

/// The facts a machine counts a qwen4exp load's ubatch walk by: the file's
/// layers and the card bytes a position of the walk holds in the quantized
/// forms its wide dense sites read ([`PlanInputs::stack`] for a file,
/// [`Stack::q8_blocks32`] for a synthetic spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stack {
    pub layers: usize,
    pub act_token_bytes: u64,
}

impl Stack {
    /// `layers` layers of a stack whose dense sites read the q8 blocks of 32
    /// of every row ([`Q8_BLOCKS32_TOKEN_BYTES`]): a synthetic spec's, which
    /// has no file types for [`PlanInputs::stack`] to read.
    #[must_use]
    pub const fn q8_blocks32(layers: usize) -> Stack {
        Stack {
            layers,
            act_token_bytes: Q8_BLOCKS32_TOKEN_BYTES,
        }
    }
}

/// The card bytes a qwen4exp ubatch walk of up to `u` positions holds: what
/// its load's allocations may not pass.
#[must_use]
pub const fn ubatch_scratch_bytes(u: u64) -> u64 {
    u * UBATCH_TOKEN_BYTES + UBATCH_FIXED_BYTES
}

/// The card scratch of a qwen4exp plan whose load runs ubatches of up to
/// `ubatch` positions: the m = 1 scratch and the ubatch walk's
/// ([`ubatch_scratch_bytes`]).
#[must_use]
pub const fn card_scratch_bytes(ubatch: u64) -> u64 {
    SCRATCH + ubatch_scratch_bytes(ubatch)
}

/// The most tokens one routed run of a ubatch walk's card route takes, and
/// so the run buffers' width: the walk routes in runs of this many tokens
/// (`crates/gpu/src/arch/qwen3moe/scratch38.rs`'s `ROUTE_ROWS`, restated
/// here — the model crate does not read the gpu crate), unless the plan
/// widened the run to the whole ubatch ([`widen_card_route`]).
pub const CARD_ROUTE_ROWS: u64 = 2_048;

/// Card bytes a run token of a ubatch walk's card route takes of the walk's
/// room in [`RouteForm::Rows`], beside its down rows
/// ([`ROUTE_DOWN_TOKEN_BYTES`]), an upper bound [derived: the gate·up input
/// `GemmAct` at K = 2,560, 8,592 B a column (q3 2,560 + q4 3,072 + q6 2,560 +
/// s8 320 + d8 80), which also holds a load whose card gate·up the 32-value
/// GEMM reads in its one input form, a `GemmAct32` of 3,200 B a column (40
/// steps of 80 B); the gate and up f32 rows 2 · 10 · 640 · 4 = 51,200 B; the
/// SwiGLU `GemmAct32` at K = 640, 800 B a column, 8,000 B; and the native FP4
/// forms beside them where NVFP4 stacks are among the file's,
/// [`ROUTE_NATIVE_TOKEN_BYTES`]]. Those are Qwen3.8-Flash-Next's widths, at
/// which no down reads the q8_1 form (640 values are no whole super-blocks).
/// Qwen4-35B-A3B's (2,048 wide, 512 an expert, eight slots) hold the SwiGLU's
/// `GemmAct` beside its `GemmAct32` where the file's downs read both, 17,024 B
/// a run token, and stay 40 KB a run token under the bound with every form
/// held.
const ROUTE_ROWS_TOKEN_BYTES: u64 = 67_792 + ROUTE_NATIVE_TOKEN_BYTES;

/// [`ROUTE_ROWS_TOKEN_BYTES`] in [`RouteForm::BothRows`] [derived: the gate·up
/// input's 32-value form, 3,200 B, beside the q8_1 one it counts].
const ROUTE_BOTH_ROWS_TOKEN_BYTES: u64 = ROUTE_ROWS_TOKEN_BYTES + 3_200;

/// [`ROUTE_ROWS_TOKEN_BYTES`] in [`RouteForm::Native`], whose gates and ups
/// leave no rows [derived: the gate·up input's native FP4 form at K = 2,560,
/// 1,444 B a column (codes 1,280, block scales 160, the column's scale 4), and
/// the SwiGLU's at K = 640, 364 B a column (320, 40 and 4), 3,640 B].
const ROUTE_NATIVE_TOKEN_BYTES: u64 = 1_444 + 3_640;

/// Card bytes a run token of a card route's down rows holds [derived: ten
/// slots of 2,560 f32; a load whose every expert runs on a card with no host
/// leg kept, an expert tier's load among them, keeps them in BF16, half].
/// They take turns in the walk's room, but for a load with an expert tier,
/// whose join reads every run's after the host's wait.
const ROUTE_DOWN_TOKEN_BYTES: u64 = 102_400;

/// Card bytes a run token of a ubatch walk's card route holds of its own, an
/// upper bound [derived: the compressed ids, the places and a landing batch's
/// places 120 B (ten u32 each); two route tables — the cols list 2 · 40 B, the
/// zero ids of a table over one expert 40 B, their tile words at the most
/// experts 2 · 8 · (320 + 512) / 2,048 = 6.5 B, the counts; the identity map
/// of the ids compression 512 words = 1 B: 247.5, rounded up; and the frames
/// [`RouteForm::Native`]'s gate and up launch writes its SwiGLU through, ten
/// columns of a frame a 64-value step 40 B and a tile's arrival word 4 B, which
/// the launch counts up from zero and leaves at zero]. The tables' expert
/// tiles and the identity map are spread over a run of [`CARD_ROUTE_ROWS`]
/// tokens.
const ROUTE_OWN_TOKEN_BYTES: u64 = 248 + 440;

pub use crate::placement::kernels::ffn::RouteForm;

/// The card route a ubatch walk's room makes place for: the most tokens its
/// runs take, the form they are held in ([`PlanInputs::route_form`]) and
/// whether the load has an expert tier, whose join keeps the down rows out of
/// the room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkRoute {
    pub run: u64,
    pub form: RouteForm,
    pub tiered: bool,
}

impl WalkRoute {
    /// The bytes a run token takes of the walk's room.
    const fn room_token_bytes(self) -> u64 {
        let rows = match self.form {
            RouteForm::Rows => ROUTE_ROWS_TOKEN_BYTES,
            RouteForm::BothRows => ROUTE_BOTH_ROWS_TOKEN_BYTES,
            RouteForm::Native => ROUTE_NATIVE_TOKEN_BYTES,
        };
        if self.tiered {
            rows
        } else {
            rows + ROUTE_DOWN_TOKEN_BYTES
        }
    }

    /// The bytes a run token holds of its own.
    const fn own_token_bytes(self) -> u64 {
        if self.tiered {
            ROUTE_OWN_TOKEN_BYTES + ROUTE_DOWN_TOKEN_BYTES
        } else {
            ROUTE_OWN_TOKEN_BYTES
        }
    }

    /// What the route adds to the scratch of a walk of up to `u` positions:
    /// its own bytes a run token, and what it widens the walk's room by.
    const fn added_bytes(self, u: u64) -> u64 {
        (walk_room_bytes(u, Some(self)) - walk_room_bytes(u, None))
            .saturating_add(self.run.saturating_mul(self.own_token_bytes()))
    }
}

/// The bytes of the card room a qwen4exp ubatch walk of up to `u` positions
/// cuts its sets of intermediates from, each from the room's start: what a
/// plan counts and what the load allocates
/// (`crates/gpu/src/arch/qwen3moe/scratch38.rs`'s `WalkRoom38`). The sets are
/// a layer's parts, whose launches one stream runs in turn and none of which
/// reads what another left: the PLE site's, a mix's, the mixer's, the shared
/// expert's and, with card experts, `route`'s run. Saturated past u64 bytes,
/// which no card holds.
#[must_use]
pub const fn walk_room_bytes(u: u64, route: Option<WalkRoute>) -> u64 {
    let front = u.saturating_mul(WALK_ROOM_TOKEN_BYTES);
    let run = match route {
        Some(r) => r.run.saturating_mul(r.room_token_bytes()),
        None => 0,
    };
    let most = if run > front { run } else { front };
    most.saturating_add(WALK_ROOM_FIXED_BYTES)
}

/// Card bytes a ubatch walk's card route holds a token of the whole unit
/// [derived: the card slots' weighted sums, `HIDDEN` f32 a row].
pub const CARD_ROUTE_ACC_TOKEN_BYTES: u64 = 10_240;

/// The tokens of one run of a card route no plan widened, at ubatches of up
/// to `u` positions.
const fn narrow_run(u: u64) -> u64 {
    if u < CARD_ROUTE_ROWS {
        u
    } else {
        CARD_ROUTE_ROWS
    }
}

/// The card bytes a qwen4exp ubatch walk's card route in `form` adds at
/// ubatches of up to `u` positions: the run buffers and route tables of
/// `min(u, CARD_ROUTE_ROWS)` run tokens past the walk's room, what the run
/// widens that room by ([`walk_room_bytes`]), and the sums a token of the
/// whole unit. Counted under [`Experts::Card`] only
/// ([`machine_for_route`]): a host-routed plan's walk holds none of it.
#[must_use]
pub const fn card_route_scratch_bytes(u: u64, form: RouteForm) -> u64 {
    let route = WalkRoute {
        run: narrow_run(u),
        form,
        tiered: false,
    };
    route.added_bytes(u) + u * CARD_ROUTE_ACC_TOKEN_BYTES
}

/// Card bytes the ubatch walk's card route holds past
/// [`card_route_scratch_bytes`] in [`RouteForm::Rows`] on a load with an
/// expert tier, at ubatches of up to `u` positions [derived: a tier layer's
/// join sums the card's and the tier's slots in slot order after the host's
/// wait, so the route keeps its card slots' down rows and places for the whole
/// unit, not one run — a run's down rows out of the walk's room and
/// (u − min(u, CARD_ROUTE_ROWS)) tokens more of [`JOIN_TOKEN_BYTES`] — and
/// the unit's tier places and their ranks among the tier slots,
/// 2 · 10 · 4 = 80 B a token].
#[must_use]
pub const fn card_tier_join_bytes(u: u64) -> u64 {
    let run = narrow_run(u);
    let plain = WalkRoute {
        run,
        form: RouteForm::Rows,
        tiered: false,
    };
    let tiered = WalkRoute {
        tiered: true,
        ..plain
    };
    tiered.added_bytes(u) - plain.added_bytes(u) + (u - run) * JOIN_TOKEN_BYTES + u * 80
}

/// Card bytes a tier layer's join keeps a token of the unit past the card
/// route's run: its card slots' down rows and places [derived:
/// 10 · 2,560 · 4 + 10 · 4; BF16 rows hold half], which a run holds a run token too
/// ([`WalkRoute::own_token_bytes`]).
const JOIN_TOKEN_BYTES: u64 = ROUTE_DOWN_TOKEN_BYTES + 40;

/// What a stage card's reserve for its card route's run of the whole
/// ubatch is called ([`widen_card_route`]): the bytes that run holds past
/// the runs of [`CARD_ROUTE_ROWS`] tokens the card's scratch counts
/// ([`route_unit_bytes`]). A load reads its run from it
/// ([`card_route_run`]).
const ROUTE_UNIT_RESERVE: &str = "card route's whole-ubatch run";

/// The card bytes the card route's run in `form` of a whole ubatch of up
/// to `u` positions adds past its runs of [`CARD_ROUTE_ROWS`] tokens: what
/// the run tokens more hold of their own and widen the walk's room by
/// ([`WalkRoute::added_bytes`]), less on a load with an expert tier
/// (`tiered`) the down rows and places the join already keeps for them
/// ([`card_tier_join_bytes`]). 0 for a ubatch of one such run; saturated
/// past u64 bytes, which no card holds.
#[must_use]
const fn route_unit_bytes(u: u64, tiered: bool, form: RouteForm) -> u64 {
    let narrow = WalkRoute {
        run: narrow_run(u),
        form,
        tiered,
    };
    let wide = WalkRoute { run: u, ..narrow };
    let kept = if tiered {
        (u - narrow.run).saturating_mul(JOIN_TOKEN_BYTES)
    } else {
        0
    };
    wide.added_bytes(u)
        .saturating_sub(narrow.added_bytes(u))
        .saturating_sub(kept)
}

/// Where a plan puts each tensor: each row's pieces as their device,
/// format and experts ([`placement::Segment`]), in the plan's row order.
pub type TensorPlaces = Vec<Vec<(Device, Format, Option<ExpertList>)>>;

/// [`TensorPlaces`] of `plan`.
#[must_use]
pub fn tensor_places(plan: &Plan<'_>) -> TensorPlaces {
    plan.rows
        .iter()
        .map(|r| {
            r.segments
                .iter()
                .map(|s| (s.device, s.format, s.experts.clone()))
                .collect()
        })
        .collect()
}

/// `machine`, a qwen4exp machine for ubatches of up to `ubatch` positions
/// ([`machine_for_route`], [`machine_bp_on`]) whose card route in `form`
/// runs in runs of [`CARD_ROUTE_ROWS`] tokens, with that run widened to the
/// whole ubatch when nothing the plan places moves for it: its stage card
/// then reserves [`route_unit_bytes`] as [`ROUTE_UNIT_RESERVE`], and a
/// ubatch walk reads each card expert's weights once instead of once a run.
/// `plan` is the caller's plan of a machine ([`PlanInputs::plan_target`]):
/// the run is widened when the stage card holds a routed expert and the plan
/// of the widened machine places every tensor where the plan of `machine`
/// does ([`tensor_places`]), so the
/// wider run takes only room no expert, table or tier would use (on a
/// unified pool the host's room shrinks with the card's reserves). The
/// reserve is the one difference between the two machines, so a plan of the
/// widened one that fails is the reserve not fitting, and keeps the runs.
/// `plan` hands each plan it makes to its second argument, which reads what
/// the caller needs of it (`read`), so the caller does not plan the machine
/// returned again: the plan of `machine` is read, and the plan of the widened
/// one only when its places equal those, the one case that machine is
/// returned. Returns the machine and the read of its plan. Refused as `plan`
/// refuses `machine`, or as [`PlaceError::MissingPlan`] when a successful
/// callback returns without handing on a plan.
pub fn widen_card_route<T>(
    mut machine: Machine,
    ubatch: u64,
    form: RouteForm,
    plan: impl Fn(&Machine, &mut dyn FnMut(&Plan<'_>)) -> Result<(), PlaceError>,
    read: impl Fn(&Plan<'_>) -> T,
) -> Result<(Machine, T), PlaceError> {
    let mut first = None;
    plan(&machine, &mut |p| first = Some((tensor_places(p), read(p))))?;
    let (held, held_read) = first.ok_or(PlaceError::MissingPlan)?;
    let bytes = route_unit_bytes(ubatch, !machine.tiers.is_empty(), form);
    let stage_expert = held.iter().flatten().any(|(device, _, experts)| {
        *device == Device::Card(0) && experts.as_ref().is_some_and(|e| !e.is_empty())
    });
    if bytes == 0 || !stage_expert {
        return Ok((machine, held_read));
    }
    let Some(stage) = machine.cards.first_mut() else {
        return Ok((machine, held_read));
    };
    stage.reserves.push((ROUTE_UNIT_RESERVE.to_string(), bytes));
    let mut wide = None;
    let mut seen = false;
    let widened = plan(&machine, &mut |p| {
        seen = true;
        if tensor_places(p) == held {
            wide = Some(read(p));
        }
    });
    if widened.is_ok() && !seen {
        return Err(PlaceError::MissingPlan);
    }
    match (widened, wide) {
        (Ok(()), Some(wide_read)) => Ok((machine, wide_read)),
        _ => {
            machine.cards[0].reserves.pop();
            Ok((machine, held_read))
        }
    }
}

/// The tokens one run of a load's card route in `form` takes at ubatches of
/// up to `u` positions on `card`, the stage card of its plan's machine
/// (`tiered`, a machine with an expert tier), and the card bytes its ubatch
/// walk may hold past the m = 1 scratch: the whole ubatch with the run's
/// reserve beside [`workstation::counted_arena_bytes`] on a card that holds
/// [`ROUTE_UNIT_RESERVE`] ([`widen_card_route`]), else at most
/// [`CARD_ROUTE_ROWS`] and the counted bytes alone. Refused by name: more
/// than one such reserve, or one of other than [`route_unit_bytes`]'s
/// bytes (none for a ubatch of one run).
pub fn card_route_run(
    card: &Card,
    u: u64,
    tiered: bool,
    form: RouteForm,
) -> Result<(u64, u64), PlaceError> {
    let counted = workstation::counted_arena_bytes(card);
    let got = reserve_rows(card, ROUTE_UNIT_RESERVE);
    let want = route_unit_bytes(u, tiered, form);
    match *got.as_slice() {
        [] => return Ok((u.min(CARD_ROUTE_ROWS), counted)),
        [b] if b == want && want > 0 => return Ok((u, counted.saturating_add(b))),
        _ => {}
    }
    Err(PlaceError::RouteUnitReserve {
        card: card.name.clone(),
        got,
        u,
        want,
    })
}

/// What a stage card's reserve for the ubatch walk's activations in the
/// forms the dense MMA tile copies is called ([`machine_for_experts`]):
/// the model-width rows rounded once to BF16 for their BF16 sites, and the
/// model-width, attention-width and SwiGLU rows in MXFP8 for their MXFP8
/// sites' W8A8 products. A load reads it from the row ([`act_forms_bytes`]).
const ACT_FORMS_RESERVE: &str = "activations' MMA forms";

/// Card bytes a position of the ubatch walk holds in [`ACT_FORMS_RESERVE`]
/// [derived: the model-width row's BF16 form, 2,560 values at 2 B and a
/// refusal word, 5,124 B; the MXFP8 forms of the model-width, attention-width
/// and SwiGLU rows, 2,560, 6,144 and 640 values at a byte, a scale byte per
/// 32 values and a refusal word each, 2,644, 6,340 and 664 B].
const ACT_FORMS_TOKEN_BYTES: u64 = 5_124 + 2_644 + 6_340 + 664;

/// What a stage card's reserve for the matrices long prompts read as 8-bit
/// planes under `word`, and for the rows they multiply, is called
/// ([`PlanInputs::settle_prompt_twins`]): the load reads the word off the row's name.
/// `None` for a word that reads none.
#[must_use]
pub const fn prompt_twin_reserve(word: PassWeights) -> Option<&'static str> {
    match word {
        PassWeights::Fp8 => Some("long prompts' MXFP8 matrices"),
        PassWeights::Fp8Shared => Some("long prompts' shared-expert MXFP8 matrices"),
        PassWeights::Int8 => Some("long prompts' int8 matrices"),
        PassWeights::File | PassWeights::Fp4 | PassWeights::Fp4Weights | PassWeights::Fp4Rows => {
            None
        }
    }
}

/// The form of the planes `word` makes of a matrix, `None` for a word that makes none a Flash-Next load reads.
#[must_use]
pub const fn prompt_twin_form(word: PassWeights) -> Option<TwinForm> {
    match word {
        PassWeights::Fp8 | PassWeights::Fp8Shared => Some(TwinForm::Mxfp8),
        PassWeights::Int8 => Some(TwinForm::Int8),
        PassWeights::File | PassWeights::Fp4 | PassWeights::Fp4Weights | PassWeights::Fp4Rows => {
            None
        }
    }
}

/// The models whose long prompts are scored over 8-bit planes, each by its layers and its
/// rows' width, with its mean KLD from the same prompts read in BF16 (`docs/serving.md`). An
/// unset `BLOOMERY_PASS_WEIGHTS` leaves another model of their architecture, Qwen4-35B-A3B
/// (40 layers of 2,048) among them, at the file's values ([`PlanInputs::settle_prompt_twins`]).
const PROMPT_TWIN_SCORED: &[(usize, usize)] = &[
    // Qwen3.8-Flash-Next (GSQ-RCO `IQ3_XXS`, 10 documents): `file` 0.00738, `int8` 0.00982, `fp8` 0.01588.
    (48, 2560),
];

/// Whether the 8-bit planes of a word nobody asked for have room on `machine`, whose stage card
/// reserves it: `plan` takes the machine, and the planes move no expert off a load that holds every
/// one on its cards without them. A load with experts off the cards already keeps the planes: a few
/// more there cost its steps little ([`prompt_twin_cost`] counts them), where the first one costs a
/// whole load its graph step. `plan` as in [`PlanInputs::settle_prompt_twins`].
fn twins_have_room(machine: &Machine, plan: impl Fn(&Machine) -> Result<u64, PlaceError>) -> bool {
    match plan(machine) {
        Err(_) => false,
        Ok(0) => true,
        Ok(_) => !matches!(plan(&without_prompt_twins(machine)), Ok(0)),
    }
}

/// `machine` with no room set aside for 8-bit planes ([`prompt_twin_reserve`]).
fn without_prompt_twins(machine: &Machine) -> Machine {
    let mut bare = machine.clone();
    for card in &mut bare.cards {
        (card.reserves).retain(|(name, _)| {
            !PROMPT_TWIN_WORDS
                .iter()
                .any(|&w| prompt_twin_reserve(w) == Some(name))
        });
    }
    bare
}

/// The routed experts the room of a load's 8-bit planes keeps off its cards: those `plan` leaves off
/// them on the settled `machine`, less those it leaves off without that room
/// ([`PlanInputs::settle_prompt_twins`]). 0 on a machine that sets none aside.
///
/// # Errors
/// What `plan` refuses.
pub fn prompt_twin_cost(
    machine: &Machine,
    plan: impl Fn(&Machine) -> Result<u64, PlaceError>,
) -> Result<u64, PlaceError> {
    let bare = without_prompt_twins(machine);
    let rows = |m: &Machine| m.cards.iter().map(|c| c.reserves.len()).sum::<usize>();
    if rows(&bare) == rows(machine) {
        return Ok(0);
    }
    Ok(plan(machine)?.saturating_sub(plan(&bare)?))
}

/// The words that read 8-bit planes, each with a reserve of its own ([`prompt_twin_reserve`]).
const PROMPT_TWIN_WORDS: [PassWeights; 3] =
    [PassWeights::Fp8Shared, PassWeights::Fp8, PassWeights::Int8];

/// A tensor's name by its layer.
type NameOf = fn(usize) -> String;

/// The matrices `word` reads as 8-bit planes in a long prompt, by role
/// ([`PlanInputs::prompt_twin_slots`]): the shared expert's gate and up, and under
/// [`PassWeights::Fp8`] and [`PassWeights::Int8`] a delta layer's three projections beside the attention
/// layer's four, no two of one layer in one role, the larger ones together so that
/// a slot fits both. The shared expert's down, the delta layer's β and α, the
/// indexer's two and the PLE pair read the file's values under every word.
const fn prompt_twin_roles(word: PassWeights) -> &'static [&'static [NameOf]] {
    const ROLES: &[&[NameOf]] = &[
        &[crate::arch::names::ffn_gate_shexp],
        &[crate::arch::names::ffn_up_shexp],
        &[names::attn_qkv, names::attn_q],
        &[names::attn_gate, names::attn_output],
        &[names::ssm_out, names::attn_k],
        &[names::attn_v],
    ];
    match word {
        PassWeights::Fp8 | PassWeights::Int8 => ROLES,
        PassWeights::Fp8Shared => ROLES.split_at(2).0,
        PassWeights::File | PassWeights::Fp4 | PassWeights::Fp4Weights | PassWeights::Fp4Rows => {
            &[]
        }
    }
}

/// A matrix a long prompt reads as 8-bit planes ([`PlanInputs::prompt_twin_slots`]):
/// `rows` rows of `k` values, those of `below`, where it names one, the last of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptTwin {
    pub name: String,
    pub below: Option<String>,
    pub rows: u64,
    pub k: u64,
    /// A hyper-connection's down, whose mix writes its columns where its normed rows
    /// stand, in the mix's own scratch: the form of no dense site's rows.
    pub mix: bool,
}

/// The bytes `card`, the stage card of a load's plan, sets aside for the
/// activations' MMA forms of ubatches of up to `u` positions: its
/// [`ACT_FORMS_RESERVE`] row, or 0 on a card without one, whose load
/// converts the f32 rows in each tile instead. Refused by name: more than
/// one such row, or one of fewer than `u` · [`ACT_FORMS_TOKEN_BYTES`].
pub fn act_forms_bytes(card: &Card, u: u64) -> Result<u64, PlaceError> {
    let got = reserve_rows(card, ACT_FORMS_RESERVE);
    let want = u * ACT_FORMS_TOKEN_BYTES;
    match *got.as_slice() {
        [] => Ok(0),
        [b] if b >= want => Ok(b),
        _ => Err(PlaceError::ActFormsReserve {
            card: card.name.clone(),
            got,
            u,
            want,
        }),
    }
}

/// Tier-card bytes a run token of the tier's block route holds
/// (`tier38`'s `BlockRoute38`) [derived: the route's ids 10 · 4 = 40 B; the
/// run's rows' `GemmAct` at K = 2,560, 8,592 B; the gate and up f32 rows
/// 2 · 10 · 640 · 4 = 51,200 B; the SwiGLU `GemmAct32` at K = 640, 800 B a
/// slot, 8,000 B; the down GEMM's f32 rows the run's pack reads, 10 · 2,560 ·
/// 4 = 102,400 B].
pub const TIER_ROUTE_RUN_TOKEN_BYTES: u64 = 170_232;

/// The most experts a layer has: the bound a tier route table is counted at
/// before the plan sets the tier's counts.
const ROUTE_EXPERTS_BOUND: u64 = 512;

/// The tier-card bytes of the tier's block route for blocks of up to `cols`
/// columns [derived: [`TIER_ROUTE_RUN_TOKEN_BYTES`] a token of one run of
/// `min(cols, CARD_ROUTE_ROWS)`; two route tables of that run's `S` slots
/// counted at [`ROUTE_EXPERTS_BOUND`] experts, each its slot list 4 · S, its
/// tile words 8 · (S / 64 + min(512, S)) and its counts 8; two identity maps
/// of 513 words; the block's slots' ranks, 10 · 4 = 40 B a column]. The
/// tier holds the tables of its own counts and the rest of this bound beside
/// them, so its block bytes are this reserve.
#[must_use]
pub const fn tier_route_scratch_bytes(cols: u64) -> u64 {
    let run = if cols < CARD_ROUTE_ROWS {
        cols
    } else {
        CARD_ROUTE_ROWS
    };
    let slots = run * 10;
    let tiles = slots / 64
        + if slots < ROUTE_EXPERTS_BOUND {
            slots
        } else {
            ROUTE_EXPERTS_BOUND
        };
    run * TIER_ROUTE_RUN_TOKEN_BYTES
        + cols * 40
        + 2 * (4 * slots + 8 * tiles + 8)
        + 2 * 4 * (ROUTE_EXPERTS_BOUND + 1)
}

/// The machine a qwen4exp plan runs on: `card` runs every one of `layers`,
/// the head and the token embedding table whole (the file's q8_0 rows, which
/// the card gathers), with this workstation's context and margin and the host
/// its card's machine has ([`workstation::placed_on`]: the pool on a unified
/// machine)
/// and the scratch of a load that runs ubatches of up to `ubatch` positions
/// ([`card_scratch_bytes`]): the size the load itself takes, read once by
/// the caller that builds this machine and opens the load. A host-routed
/// plan's load ([`Experts::Host`]); a card one's
/// ([`machine_for_experts`]) beside the ubatch walk's card route.
#[must_use]
pub fn machine(card: CardSpec, stack: Stack, ubatch: u64) -> Machine {
    machine_for_experts(card, stack, ubatch, Experts::Host)
}

/// [`machine_for_route`] with the card route counted in [`RouteForm::Rows`],
/// the larger form.
#[must_use]
pub fn machine_for_experts(card: CardSpec, stack: Stack, ubatch: u64, experts: Experts) -> Machine {
    machine_for_route(card, stack, ubatch, experts, RouteForm::Rows)
}

/// [`machine`] for a plan whose routed experts go where `experts` says: under
/// [`Experts::Card`] the scratch the ubatch walk's card route in `form` adds
/// ([`card_route_scratch_bytes`]) is counted beside the ubatch's — the walk
/// holds those buffers when the plan puts experts on the card. A unified
/// card's stage reserves the activations' MMA forms
/// ([`ACT_FORMS_RESERVE`]): the dense MMA tile reads them, and the plan
/// sees the pool, not the compute capability or the sites' formats, so
/// another unified card's load, or a load with no site of a form, leaves
/// those bytes unread. A discrete card reserves none, and its dense MMA
/// tile, where its device runs it, converts the f32 rows in each tile.
#[must_use]
pub fn machine_for_route(
    card: CardSpec,
    stack: Stack,
    ubatch: u64,
    experts: Experts,
    form: RouteForm,
) -> Machine {
    let route = match experts {
        Experts::Host => 0,
        Experts::Card => card_route_scratch_bytes(ubatch, form),
    };
    let scratch = card_scratch_bytes(ubatch) + ubatch * stack.act_token_bytes + route;
    let mut machine = workstation::placed_on(card, stack.layers, scratch);
    if card.integrated {
        machine.cards[0].reserves.push((
            ACT_FORMS_RESERVE.to_string(),
            ubatch * ACT_FORMS_TOKEN_BYTES,
        ));
    }
    machine
}

/// What the MTP draft's reserve on the stage card of a plan (b′) machine is
/// called ([`machine_bp`]): its card bytes and arena
/// ([`MtpInputs::card_bytes`]).
pub const MTP_RESERVE: &str = "MTP draft";

/// Tokens one chunk of the Qwen3.6 card leg's prompt-batch service runs.
/// [`tier_batch`] is the qwen4exp plan's figure, not this one.
pub const LEG_TIER_CHUNK: u64 = 8;

/// The Qwen3.6 card leg's prompt-batch bytes ([`TierBatchBytes`]): the tier
/// card's staging, one chunk of the leg's scratch and the host's rows, for
/// blocks of the host union's columns. [`tier_batch`] is the qwen4exp plan's
/// figure.
pub fn leg_tier_batch(inputs: &PlanInputs) -> Result<TierBatchBytes, PlacementError> {
    let spec = &inputs.spec;
    let moe = spec.routed().ok_or_else(|| PlacementError::Metadata {
        key: "Qwen3.6 expert tier".into(),
        detail: "a dense model has no routed experts for an expert tier".into(),
    })?;
    let (expert_ff, n_used) = (u64::from(moe.expert_ff), u64::from(moe.top_k));
    workstation::try_tier_leg_batch_bytes_of(
        u64::from(spec.hidden),
        expert_ff,
        n_used,
        (LEG_TIER_CHUNK, crate::moe::UNION_MAX_COLS as u64),
        leg_down_forms(Program::Qwen35Body, &inputs.model),
        false,
    )
}

/// The expert tier's prompt-batch bytes a qwen4exp plan (b′) reserves
/// ([`machine_bp`]) for a load whose ubatches take up to `ubatch` positions.
/// The host tier's batch port is made for blocks as wide as the ubatch
/// (`Body38`'s host columns, at least [`PASS_ROWS`]), and its tier side is
/// the common one: on the tier card the staging of a block — the
/// activations, the tier places, their q8_1 form (the same 8,592 bytes a
/// column at the model width as the card route's gate·up input), the down
/// outputs by slot ([`tier_batch_staging_bytes`]) — and on the host, per
/// exchange set, the rows the tier hands back and the places it reads
/// ([`tier_batch_host_bytes`]). The tier's block scratch is its block
/// route's at those columns ([`tier_route_scratch_bytes`]): the tier runs
/// its slots of a block through the route the stage card runs its own
/// through, into the staging's down outputs, and writes its slots' rows
/// into the host's rows itself.
#[must_use]
pub fn tier_batch(spec: &ModelSpec, ubatch: u64) -> TierBatchBytes {
    let n_used = spec.routed().map_or(0, |m| u64::from(m.top_k));
    tier_batch_of(u64::from(spec.hidden), n_used, ubatch)
}

/// [`tier_batch`] for rows of `n_embd` routed to `n_used` experts.
const fn tier_batch_of(n_embd: u64, n_used: u64, ubatch: u64) -> TierBatchBytes {
    let cols = if ubatch > PASS_ROWS as u64 {
        ubatch
    } else {
        PASS_ROWS as u64
    };
    TierBatchBytes {
        staging: tier_batch_staging_bytes(n_embd, n_used, cols),
        scratch: tier_route_scratch_bytes(cols),
        host: tier_batch_host_bytes(n_embd, n_used, cols),
        leg: None,
    }
}

/// Plan (b′) for a qwen4exp file (`--place bp`): the A6000 runs every one
/// of `layers`, the head and the token embedding as
/// [`machine_for_experts`] lays it out under [`Experts::Card`] for
/// ubatches of up to `ubatch` positions, its scratch with the ubatch walk's
/// tier join beside it ([`card_tier_join_bytes`]), with `draft` — the MTP draft's
/// card bytes ([`MtpInputs::card_bytes`]) when the draft runs beside the
/// target — as its named reserve [`MTP_RESERVE`]; the 3090 is an expert
/// tier beside the host, with no stage, its prompt-batch service `batch`
/// ([`tier_batch`]) a named reserve on it and on the host.
///
/// **The split.** The planner fills the A6000 first and then the tier with
/// each layer's next ids, each card to its own budget, so the A6000 keeps
/// the counts plan (a) gives it less what the tier join's scratch takes,
/// and the tier takes the next ids it holds after them. That is the rule this plan keeps, from
/// the per-slot costs:
/// - the residency machine holds the tier's experts away for the load's
///   life (never admitted, never a victim), so the tier's share of a
///   pass's routed slots is the routing mass of its fixed ids — about
///   its count over the 512 experts under the id prefix, whatever the
///   A6000 keeps — and the A6000's residency serves the hottest of the
///   other ids;
/// - an expert the A6000 gives up under its budget goes to the host, not
///   the tier (the tier is at its own budget), and a host slot costs four
///   to five A6000 slots, so a smaller A6000 share trades one card slot for
///   four or five card slots' time on the host leg, which wins only where
///   the host leg sits well under the A6000's; how far under is a hit-rate
///   question, which a plan made before any routing cannot answer;
/// - so the tier takes from the A6000 in routed mass, not in count: its
///   fixed ids carry the share of the routing that plan (a)'s residency
///   served on the A6000 (and the rest from the host), and the A6000's leg
///   shortens by that share while the tier's runs beside it.
///
/// The per-card counts at 4,096 positions and their derivation are pinned in
/// `crates/model/tests/qwen4exp_meta.rs` (plain) and
/// `crates/model/tests/qwen4exp_mtp_meta.rs` (with the draft). The machine is
/// the named reproduction of the maintainer's two cards; a load lays out
/// [`machine_bp_on`] over the cards its placement resolved on the census.
#[must_use]
pub fn machine_bp(stack: Stack, ubatch: u64, draft: Option<u64>, batch: TierBatchBytes) -> Machine {
    machine_bp_on((A6000, RTX_3090), stack, ubatch, draft, batch)
}

/// [`machine_bp`] with `stage` the stage card and `tier` its expert tier
/// card: the cards a placement resolved on this process's devices.
#[must_use]
pub fn machine_bp_on(
    (stage, tier): (CardSpec, CardSpec),
    stack: Stack,
    ubatch: u64,
    draft: Option<u64>,
    batch: TierBatchBytes,
) -> Machine {
    let mut m = machine_for_experts(stage, stack, ubatch, Experts::Card);
    m.cards[0].scratch_bytes += card_tier_join_bytes(ubatch);
    m.cards[0]
        .reserves
        .extend(draft.map(|b| (MTP_RESERVE.to_string(), b)));
    m.tiers.push(workstation::tier_card(tier, batch));
    m.host_mut()
        .reserves
        .push((TIER_BATCH_HOST_RESERVE.to_string(), batch.host));
    m
}

/// The bytes of each of `card`'s reserves named `name`, in order.
fn reserve_rows(card: &Card, name: &str) -> Vec<u64> {
    card.reserves
        .iter()
        .filter(|(n, _)| n == name)
        .map(|&(_, b)| b)
        .collect()
}

/// The plan of the MTP draft `mtp` beside the target on `machine`, at the
/// store walk's rows its room allows. `plan_at` plans at given rows.
///
/// The rule, in one place: [`StoreRows::Most`] when the plan with the larger
/// arena holds and keeps every routed expert on the card that the plan with
/// the smaller one keeps (so it costs no card expert, and no slot or context
/// either, which the same plan at the same slots and context holds);
/// [`StoreRows::Least`] otherwise. Inputs that name their rows
/// ([`MtpInputs::asking`]) plan at them, and a plan (b′) machine's stage card
/// holds the draft's bytes as the caller's reserve row, which names the
/// smaller arena ([`MtpInputs::card_bytes_of`]).
fn choose_store_rows<'a>(
    mtp: &MtpInputs,
    machine: &Machine,
    plan_at: impl Fn(StoreRows) -> Result<MtpPlan<'a>, PlaceError>,
) -> Result<MtpPlan<'a>, PlaceError> {
    if let Some(rows) = mtp.asked {
        return plan_at(rows);
    }
    if !machine.tiers.is_empty() {
        let mut plan = plan_at(StoreRows::Least)?;
        plan.store_why = StoreWhy::Reserve;
        return Ok(plan);
    }
    let mut least = plan_at(StoreRows::Least)?;
    match plan_at(StoreRows::Most) {
        Ok(mut most) => {
            let (kept, held) = (least.plan.cards[0].experts, most.plan.cards[0].experts);
            if held >= kept {
                most.store_why = StoreWhy::Room;
                Ok(most)
            } else {
                least.store_why = StoreWhy::Displaces {
                    experts: kept - held,
                };
                Ok(least)
            }
        }
        Err(_) => {
            least.store_why = StoreWhy::Short;
            Ok(least)
        }
    }
}

/// The stage cards' [`MTP_RESERVE`] rows against `want`: none for `None`,
/// exactly one of `want` bytes on the one stage card for `Some`; anything
/// else is refused by name ([`PlaceError::DraftReserve`]).
fn check_draft_reserve(machine: &Machine, want: Option<u64>) -> Result<(), PlaceError> {
    for (i, card) in machine.cards.iter().enumerate() {
        let got = reserve_rows(card, MTP_RESERVE);
        let ok = match want {
            Some(b) if i == 0 => got == [b],
            _ => got.is_empty(),
        };
        if !ok {
            return Err(PlaceError::DraftReserve {
                card: card.name.clone(),
                got,
                want,
            });
        }
    }
    Ok(())
}

/// One file's per-layer bytes beside the weights, all on the card:
/// - a GDN layer: its recurrent state (`v_heads` heads of `state × state`
///   f32) and its conv ring (`conv − 1 + PASS_ROWS` rows of the conv's
///   channels, `2·k_heads·state + v_heads·state`, in f32), both fixed by the
///   file; its one state lane is stamped
///   (`runtime::stores::delta_lane_bytes`) and beside it are the chunked
///   prompt rule's carry (`runtime::stores::delta_carry_bytes`) and a verify
///   record (`runtime::stores::delta_record_bytes`) of
///   `runtime::stores::DELTA_VERIFY_ROWS` rows on a qwen4exp file, of
///   [`PASS_ROWS`] on a qwen35moe load that verifies drafted rows and none
///   on a plain one ([`KvLayout::of_spec_verifying`]);
/// - the PLE site's layer, beside that: the PLE conv ring
///   (`(taps − 1)·dilation + PASS_ROWS` rows of `streams · n_embd` f32);
/// - an attention layer: a position's K and V (`2 · kv_heads · head_dim`
///   values — f16, or q8_0's two-plane layout when the load runs its cache
///   in it ([`KvLayout::in_q8`], the cache lever's `q8_0`), a selecting
///   layer's planes as well); with the selector, also a pooled key (`idx_dim`
///   f16, in either layout) per pool of `ratio` positions, the last pool
///   counted whole, and a raw indexer key ring of `ratio − 1 + PASS_ROWS`
///   rows of `idx_dim` f16 whatever the context
///   (`runtime::stores::selecting_bytes`).
#[derive(Clone, Debug)]
pub struct KvLayout {
    /// Per layer: its kind.
    kinds: Vec<Kind>,
    /// A GDN layer's state and conv ring, in bytes.
    recurrent: u64,
    /// The replay table beside one delta store, zero when it has no verify record.
    replay: u64,
    /// What one checkpoint copies of a GDN layer: the state lane, the conv
    /// ring ([`recurrent_bytes`]) and the carry.
    copy: u64,
    /// The PLE site's layer and its conv ring's bytes.
    ple: Option<(usize, u64)>,
    /// An attention layer's K and V heads and their width.
    kv_heads: usize,
    head_dim: usize,
    /// The selector's key width and each layer's pool (0 on a GDN layer);
    /// `None` on a qwen35moe file.
    select: Option<(usize, Vec<usize>)>,
    /// The selector's rows kept per query (`top_k`); 0 without the selector.
    top_k: u64,
    /// Storage format of an attention layer's K and V planes (`F16` by default).
    kv: KvPair,
    /// The by-position buffers a load of this layout holds in rooms: the selecting layers'
    /// K/V planes and pooled keys ([`KvLayout::rooms_of`]); `None` on a layout whose stores are
    /// plain buffers (a file without the selector).
    rooms: Option<PosLayout>,
    /// The stage rope table, in bytes a position: `rope.dimension_count`
    /// f32. The body copies one table at load, not one per sequence. A media
    /// sequence's own table is outside this count.
    rope_row: u64,
}

impl KvLayout {
    /// The layout `spec` describes for a load that does not verify drafted
    /// rows ([`KvLayout::of_spec_verifying`]).
    ///
    /// # Errors
    ///
    /// The layout's refusal of the description ([`KvLayout::of_spec_verifying`]).
    pub fn of_spec(spec: &ModelSpec) -> Result<KvLayout, PlacementError> {
        KvLayout::of_spec_verifying(spec, false)
    }

    /// The layout `spec` describes, every GDN layer keeping one stamped lane
    /// of state, the carry and a verify record ([`gdn_bytes`]): under
    /// [`PROGRAM`] of `DELTA_VERIFY_ROWS` rows on every load, under the
    /// Qwen3.5 body of [`PASS_ROWS`] rows on a load that verifies drafted
    /// rows (`verifies`) and none otherwise. A layer is a GQA layer (a plane
    /// of every position, or the token-pool selector's pooled keys) or a
    /// gated-delta-rule layer; the layers of one kind share one shape.
    ///
    /// # Errors
    ///
    /// A layer whose stores this layout does not size, or whose shape is not
    /// its kind's first, by layer ([`PlacementError::Unimplemented`]).
    pub fn of_spec_verifying(spec: &ModelSpec, verifies: bool) -> Result<KvLayout, PlacementError> {
        let mut kinds = Vec::with_capacity(spec.layers.len());
        let mut pools = Vec::with_capacity(spec.layers.len());
        let mut gdn: Option<&DeltaRule> = None;
        let mut attn = None;
        let mut top_k = 0u64;
        for (layer, l) in spec.layers.iter().enumerate() {
            let refuse = |what: &str| unsized_layer(layer, what);
            match &l.mixer {
                Mixer::Gqa(g) => {
                    if g.window.is_some() || g.value_dim != g.head_dim {
                        return Err(refuse(
                            "a windowed GQA layer or one with its own value width",
                        ));
                    }
                    let (pool, idx_dim) = match &g.select {
                        None => (0, None),
                        Some(Selector::TokenPool { pool: 0, .. }) => {
                            return Err(refuse("a token-pool selector of no positions a pool"));
                        }
                        Some(Selector::TokenPool {
                            d, pool, top_k: k, ..
                        }) => {
                            top_k = u64::from(*k);
                            (*pool as usize, Some(*d))
                        }
                        Some(_) => return Err(refuse("a GQA layer selecting by another rule")),
                    };
                    let shape = (g.kv_heads, g.head_dim, idx_dim);
                    if *attn.get_or_insert(shape) != shape {
                        return Err(refuse("a GQA layer of another shape than the first's"));
                    }
                    kinds.push(Kind::Attention);
                    pools.push(pool);
                }
                Mixer::DeltaRule(d) if matches!(d.kind, DeltaKind::Gdn { .. }) => {
                    if *gdn.get_or_insert(d) != d {
                        return Err(refuse(
                            "a delta-rule layer of another shape than the first's",
                        ));
                    }
                    kinds.push(Kind::DeltaRule);
                    pools.push(0);
                }
                other => return Err(refuse(other.what())),
            }
        }
        let record_rows = if program_of(spec.arch) == Some(PROGRAM) {
            DELTA_VERIFY_ROWS
        } else if verifies {
            PASS_ROWS
        } else {
            0
        };
        let (recurrent, copy) = gdn.map_or((0, 0), |d| {
            gdn_bytes(
                d.v_heads as usize,
                d.k_heads as usize,
                d.d as usize,
                d.conv as usize,
                record_rows,
            )
        });
        let (kv_heads, head_dim, idx_dim) = attn.unwrap_or((0, 0, None));
        let mut layout = KvLayout {
            kinds,
            recurrent,
            replay: if record_rows > 0 {
                runtime::stores::DELTA_REPLAY_BYTES
            } else {
                0
            },
            copy,
            ple: ple_site(spec)?,
            kv_heads: kv_heads as usize,
            head_dim: head_dim as usize,
            select: idx_dim.map(|d| (d as usize, pools)),
            top_k,
            kv: KvPair::F16,
            rooms: None,
            rope_row: spec.gqa().map_or(0, |g| u64::from(g.rope.dims)) * F32_BYTES,
        };
        layout.rooms = layout.rooms_of();
        Ok(layout)
    }

    /// The by-position buffers of the layout's selecting layers, `None` on a layout without the
    /// selector: K and V planes of `kv_heads` runs of `[ctx][head]` (f16, or q8_0's data and
    /// scales), read by the selector's top-k (`Select`), and the pooled keys of a pool of
    /// positions, which the indexer scans every step (`Scan`).
    fn rooms_of(&self) -> Option<PosLayout> {
        let (idx_dim, pools) = self.select.as_ref()?;
        let planes = plane_bufs(
            (self.kv_heads, self.head_dim),
            self.kv,
            Access::Select { rows: self.top_k },
        );
        let layers = self
            .kinds
            .iter()
            .zip(pools)
            .map(|(kind, &pool)| match kind {
                Kind::Attention => {
                    let mut bufs = planes.clone();
                    bufs.push(PosBuf {
                        what: "pooled keys",
                        row: *idx_dim as u64 * F16_BYTES,
                        per: pool as u64,
                        runs: 1,
                        access: Access::Scan,
                    });
                    bufs
                }
                Kind::DeltaRule => Vec::new(),
            })
            .collect();
        Some(PosLayout::new(layers))
    }

    /// The same layout with an attention layer's K/V planes in `kv`.
    #[must_use]
    pub fn with_kv(mut self, kv: KvPair) -> KvLayout {
        self.kv = kv;
        self.rooms = self.rooms_of();
        self
    }

    /// Borrowed variant of [`KvLayout::with_kv`].
    #[must_use]
    pub fn in_kv(&self, kv: KvPair) -> KvLayout {
        self.clone().with_kv(kv)
    }

    /// Storage format of an attention layer's K and V planes.
    #[must_use]
    pub const fn kv_pair(&self) -> KvPair {
        self.kv
    }

    /// The same layout with an attention layer's K/V planes in q8_0's
    /// two-plane layout.
    #[must_use]
    pub fn in_q8(self) -> KvLayout {
        self.with_kv(KvPair {
            k: KvSideFmt::Q8_0,
            v: KvSideFmt::Q8_0,
        })
    }

    /// [`KvLayout::in_q8`] when `q8`, else the same layout: the one place a
    /// chosen cache format reaches the plan's layout.
    #[must_use]
    pub fn in_q8_if(self, q8: bool) -> KvLayout {
        if q8 { self.in_q8() } else { self }
    }

    /// The same layout with an attention layer's K/V planes in q8_0's layout when `q8`, in f16's
    /// otherwise, whichever the layout is in now: the two formats' rooms side by side.
    #[must_use]
    pub fn in_format(&self, q8: bool) -> KvLayout {
        self.in_kv(if q8 {
            KvPair {
                k: KvSideFmt::Q8_0,
                v: KvSideFmt::Q8_0,
            }
        } else {
            KvPair::F16
        })
    }

    /// Whether an attention layer's K/V planes are in q8_0's layout
    /// ([`KvLayout::in_q8`]).
    #[must_use]
    pub const fn is_q8(&self) -> bool {
        matches!(
            self.kv,
            KvPair {
                k: KvSideFmt::Q8_0,
                v: KvSideFmt::Q8_0,
            }
        )
    }

    /// The bytes the whole trunk `spec` describes holds at `ctx_max` positions in `kv`.
    pub fn trunk_bytes_kv(
        spec: &ModelSpec,
        ctx_max: u64,
        kv: KvPair,
    ) -> Result<u64, PlacementError> {
        let layout = KvLayout::of_spec(spec)?.with_kv(kv);
        Ok((0..spec.layers.len())
            .map(|layer| layout.layer_bytes(layer, ctx_max))
            .sum())
    }

    /// The bytes the whole trunk `spec` describes holds at `ctx_max` positions: every layer's
    /// ([`KvLayout::of_spec`]), its plain attention layers' planes in q8_0's two-plane layout
    /// when `q8` ([`KvLayout::in_q8`]). A GDN layer's stores are the same either way, so one
    /// sum serves a trunk of any layers.
    ///
    /// # Errors
    ///
    /// The layout's refusal of the description ([`KvLayout::of_spec_verifying`]).
    pub fn trunk_bytes(spec: &ModelSpec, ctx_max: u64, q8: bool) -> Result<u64, PlacementError> {
        let kv = if q8 {
            KvPair {
                k: KvSideFmt::Q8_0,
                v: KvSideFmt::Q8_0,
            }
        } else {
            KvPair::F16
        };
        Self::trunk_bytes_kv(spec, ctx_max, kv)
    }
}

/// A GDN layer's resident bytes and what one checkpoint of it copies, with a
/// verify record of `record_rows` rows: `(recurrent, copy)`. A checkpoint
/// copies the state lane, the conv ring ([`recurrent_bytes`]) and the carry
/// ([`delta_carry_bytes`]); beside them the card holds the lane's stamp
/// ([`delta_lane_bytes`] at one lane) and the record
/// ([`delta_record_bytes`]).
fn gdn_bytes(
    v_heads: usize,
    k_heads: usize,
    state: usize,
    conv: usize,
    record_rows: usize,
) -> (u64, u64) {
    let copy =
        recurrent_bytes(v_heads, k_heads, state, conv) + delta_carry_bytes(v_heads, k_heads, state);
    let beside =
        delta_lane_bytes(v_heads, state, 1) + delta_record_bytes(v_heads, state, record_rows);
    (copy + beside, copy)
}

/// The refusal of layer `layer`, whose `what` this layout does not size.
fn unsized_layer(layer: usize, what: &str) -> PlacementError {
    PlacementError::Unimplemented(vec![Unimplemented {
        layer: Some(layer),
        feature: format!(
            "{what}: this plan sizes the stores of the GQA layers of one shape (a plane of every \
             position, or the token-pool selector's pooled keys) and the gated-delta-rule layers \
             of one shape"
        ),
    }])
}

/// The PLE site's layer and its conv ring's bytes: the one layer that carries
/// [`Extra::Ple`], with the ring the engram dimensions give it; `None` for a
/// file with no site. A second site, or a site without its dimensions, is
/// refused by layer.
fn ple_site(spec: &ModelSpec) -> Result<Option<(usize, u64)>, PlacementError> {
    let mut sites = spec
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| l.extras.contains(&Extra::Ple))
        .map(|(layer, _)| layer);
    let Some(layer) = sites.next() else {
        return Ok(None);
    };
    if let Some(second) = sites.next() {
        return Err(unsized_layer(second, "a second PLE site"));
    }
    let Some(EngramSpec {
        max_ngram,
        rule: NgramRule::Ple { conv, .. },
        ..
    }) = spec.engram
    else {
        return Err(unsized_layer(
            layer,
            "a PLE site without the PLE dimensions",
        ));
    };
    let ring = ple_ring_bytes(
        conv as usize,
        max_ngram as usize,
        streams(spec),
        hidden(spec),
    );
    Ok(Some((layer, ring)))
}

/// The hyper-connection streams of a residual row (1 without).
fn streams(spec: &ModelSpec) -> usize {
    spec.hc.map_or(1, |hc| hc.streams as usize)
}

/// The values of a residual row of one stream.
fn hidden(spec: &ModelSpec) -> usize {
    spec.hidden as usize
}

/// Card bytes one resident sequence of a qwen4exp load holds beside its
/// per-layer stores, apart from its replay table ([`PlanInputs::seq_terms`]):
/// the step's one row and the pass's [`PASS_ROWS`] rows of the four streams
/// — the arena rows a sequence's own draft walks read, held in its own
/// buffers while the arenas address whichever sequence is live — and the
/// lane word every delta launch of the sequence reads [derived: `(1 +
/// PASS_ROWS) · streams · n_embd` f32, one u32 device word]. The engine's own
/// owner of the rows term is `Body38`'s `seq38_bytes`; the gate holds the two
/// equal.
#[must_use]
pub fn slot_resident_bytes(spec: &ModelSpec) -> u64 {
    ((1 + PASS_ROWS) * streams(spec) * hidden(spec) * std::mem::size_of::<f32>() + 4) as u64
}

impl KvLayout {
    /// Attention layer `layer`'s bytes at `ctx_max` positions: its
    /// positional rows, and a selecting layer's raw key ring, which a
    /// checkpoint copies.
    fn attention_bytes(&self, layer: usize, ctx_max: u64) -> (u64, u64) {
        let head = self.head_dim as u64;
        let kb = self.kv.k.row_bytes(head).unwrap_or(head * F16_BYTES);
        let vb = self.kv.v.row_bytes(head).unwrap_or(head * F16_BYTES);
        match &self.select {
            Some((idx_dim, pools)) => {
                let pool = pools.get(layer).copied().filter(|&p| p > 0).expect(
                    "KvLayout: an attention layer's pool (of_spec_verifying refuses 0 there)",
                );
                let ctx = usize::try_from(ctx_max).expect("KvLayout: a context of usize");
                (
                    selecting_rows_bytes_pair(self.kv_heads, kb, vb, *idx_dim, pool, ctx),
                    index_ring_bytes(*idx_dim, pool),
                )
            }
            None => (kv_plane_bytes_pair(self.kv_heads, kb, vb, ctx_max), 0),
        }
    }

    /// The host bytes one saved sequence state of `positions` positions holds
    /// of the file's own layers: every attention layer's positional rows
    /// and the current recurrent state plus saved points bounded by the
    /// context and checkpoint budget: each GDN layer's committed lane and
    /// conv ring, the PLE ring and each selecting layer's raw key ring.
    fn state_bytes(&self, positions: u64) -> u64 {
        let rows: u64 = (0..self.kinds.len())
            .filter(|&l| self.kinds[l] == Kind::Attention)
            .map(|l| self.attention_bytes(l, positions).0)
            .sum();
        let price = self.checkpoint_price();
        rows + (1 + price.saved_points(positions)) * price.point_bytes
    }

    /// One checkpoint's bytes and spacing: each GDN layer's copy, the PLE
    /// ring and each selecting layer's raw key ring, taken every
    /// [`UBATCH_PLANNED`] positions, the Qwen3.8 body's spacing. A Qwen3.5
    /// or Qwen3.6 body spaces its points by the load's ubatch instead; their
    /// files carry no PLE table, and this price reaches only the row table's
    /// host floor, which a load without one never reads.
    fn checkpoint_price(&self) -> runtime::seqstate::Price {
        let gdn = self.kinds.iter().filter(|&&k| k == Kind::DeltaRule).count() as u64;
        let rings = (0..self.kinds.len())
            .filter(|&l| self.kinds[l] == Kind::Attention)
            .map(|l| self.attention_bytes(l, 0).1)
            .sum::<u64>();
        runtime::seqstate::Price {
            point_bytes: gdn * self.copy + self.ple.map_or(0, |(_, bytes)| bytes) + rings,
            every: UBATCH_PLANNED as u32,
        }
    }
}

/// A GQA layer's K and V planes as by-position buffers: `kv_heads` runs of `[ctx][head]` each,
/// f16, or quantized data and scales per side (`KvPair`).
fn plane_bufs((kv_heads, head_dim): (usize, usize), kv: KvPair, access: Access) -> Vec<PosBuf> {
    let runs = kv_heads as u64;
    let plane = |what, row| PosBuf {
        what,
        row,
        per: 1,
        runs,
        access,
    };
    if kv.is_f16() {
        let row = head_dim as u64 * F16_BYTES;
        vec![plane("K plane", row), plane("V plane", row)]
    } else {
        let k_code = kv.k.row_code_words(head_dim).unwrap_or(head_dim / 2) as u64 * 4;
        let k_scale = kv.k.row_scale_u16s(head_dim).unwrap_or(0) as u64 * 2;
        let v_code = kv.v.row_code_words(head_dim).unwrap_or(head_dim / 2) as u64 * 4;
        let v_scale = kv.v.row_scale_u16s(head_dim).unwrap_or(0) as u64 * 2;
        let mut out = Vec::with_capacity(4);
        out.push(plane("K data", k_code));
        if k_scale > 0 {
            out.push(plane("K scales", k_scale));
        }
        out.push(plane("V data", v_code));
        if v_scale > 0 {
            out.push(plane("V scales", v_scale));
        }
        out
    }
}

impl KvBytes for KvLayout {
    fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
        let ple = match self.ple {
            Some((site, bytes)) if site == layer => bytes,
            _ => 0,
        };
        let own = match self.kinds.get(layer) {
            Some(Kind::DeltaRule) => self.recurrent,
            Some(Kind::Attention) => {
                let (rows, ring) = self.attention_bytes(layer, ctx_max);
                rows + ring
            }
            None => 0,
        };
        own + ple
    }

    /// The selecting layers' planes and pooled keys, the stores a room backs; a plain attention
    /// layer's cache is plain device tensors on the loads that read this layout, so none of it
    /// moves.
    fn rooms(&self) -> Option<&PosLayout> {
        self.rooms.as_ref()
    }

    fn stage_position_bytes(&self, ctx_max: u64) -> u64 {
        self.rope_row * ctx_max
    }

    /// The selecting layers' planes are host-capable rooms whose body yields host experts to
    /// their growth (`Body38`'s `KvRoomBody::host_grow`); a layout with no such buffer has
    /// none to grow.
    fn host_yields(&self) -> bool {
        self.rooms.as_ref().is_some_and(PosLayout::host_capable)
    }

    /// The same planes' room is made by the card experts of the body's residency machine
    /// (`Body38`'s `KvRoomBody::fit_yield`).
    fn experts_give(&self) -> bool {
        self.rooms.as_ref().is_some_and(PosLayout::host_capable)
    }
}

// ------------------------------------------------------------- the MTP draft

/// How the MTP layer's program holds one of its file's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpLoad {
    /// On the card in its file type's card format, for `role`.
    Card(Role),
    /// Decoded to f32 at load (from Q8_0 or K-quant) and held as the derived
    /// weight [`mtp_widened`] names, for `role`; the file's tensor itself is
    /// not uploaded.
    Widened(Role),
    /// Decoded on the host (from K-quant Q4_K/Q5_K/Q6_K or BF16 routed stacks)
    /// and repacked into `DevWeight::Q8_0` planes at load for `role`, held as
    /// the derived weight [`mtp_widened`] names — the Q8_0 kernels read it
    /// through [`MtpTensor::held`]; the file's tensor itself is not uploaded.
    RequantQ8(Role),
    /// Read only by a selecting layer's indexer: never loaded.
    Unread,
}

/// One tensor of the MTP layer's file: its name under `blk.{index}.`, its
/// file type and shape in ggml's `ne` order (`None` for an unread tensor,
/// taken in any form), and how the program holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpTensor {
    pub stem: &'static str,
    pub form: Option<(GgmlType, Vec<u64>)>,
    pub load: MtpLoad,
}

impl MtpTensor {
    /// Its name in the draft file of layer `index`.
    #[must_use]
    pub fn name(&self, index: u32) -> String {
        format!("blk.{index}.{}", self.stem)
    }

    /// The name the program holds it under once loaded, which is the name of
    /// its row in the draft's plan: its file name where the loader uploads
    /// the file's tensor ([`MtpLoad::Card`]), the derived name
    /// [`mtp_widened`] gives where the load decodes it first
    /// ([`MtpLoad::Widened`], [`MtpLoad::RequantQ8`]). The loader files the
    /// weight under it and the walks read it by it, so no second spelling of
    /// the rule exists. An unread tensor ([`MtpLoad::Unread`]) is held
    /// nowhere; its file name is returned and nothing resolves it.
    #[must_use]
    pub fn held(&self, index: u32) -> String {
        match self.load {
            MtpLoad::Widened(_) | MtpLoad::RequantQ8(_) => mtp_widened(index, self.stem),
            MtpLoad::Card(_) | MtpLoad::Unread => self.name(index),
        }
    }
}

/// The derived weight a [`MtpLoad::Widened`] or [`MtpLoad::RequantQ8`] tensor
/// `stem` of layer `index` is held as ([`MtpTensor::held`]).
#[must_use]
pub fn mtp_widened(index: u32, stem: &str) -> String {
    format!("derived.blk.{index}.{stem}")
}

/// The rows a merged `[hc_*_down | hc_*_inject]` tensor of `rows` rows (rank + streams) holds
/// after the load splits it, where it is held in Q8_0 planes: every row, then zero rows to a
/// whole 16, so one gemm32 runs the down and the inject together (`Weights::split_rows_f32_tail`,
/// its `pad_rows`). A BF16 one keeps its down rows alone and adds none.
#[must_use]
pub const fn mtp_split_rows(rows: u64) -> u64 {
    rows.next_multiple_of(16)
}

/// The plan row of the zero rows the split adds to the merged tensor `stem` of layer `index`
/// held in Q8_0 planes ([`mtp_split_rows`]). No weight is held under the name: the split files
/// the padded rows under the down's name, and the loader uploads nothing for a `derived.` row.
#[must_use]
pub fn mtp_split_pad(index: u32, stem: &str) -> String {
    format!("derived.blk.{index}.{stem}.pad")
}

/// Every tensor of the dense MTP layer `d` describes, in the form its program
/// reads: attention (the query projection writing each head's gate beside it
/// when the layer has the output gate), its two hyper-connection sites (the
/// inject widened to f32, as the target's is f32), the router and the shared
/// expert, the routed stacks, the input join (`nextn.eh_proj`, `enorm`,
/// `hnorm`) and the gated-residual head (`nextn.hc_head_*`), each Q8_0 or
/// F32; the indexer's four, unread. Refused by name: a layer that is not a
/// routed GQA layer with a gated shared expert in gated hyper-connections.
pub fn mtp_tensors(d: &MtpDraft) -> Result<Vec<MtpTensor>, PlacementError> {
    let refuse = |what: &str| PlacementError::Metadata {
        key: "mtp layer".to_string(),
        detail: format!(
            "{what}; the MTP program loads a routed GQA layer with a gated shared expert in \
             gated hyper-connections"
        ),
    };
    let Mixer::Gqa(g) = &d.layer.mixer else {
        return Err(refuse("its mixer is not GQA"));
    };
    let Ffn::Moe(m) = &d.layer.ffn else {
        return Err(refuse("its FFN is dense"));
    };
    let shared = m
        .shared
        .filter(|s| s.sigmoid_gate)
        .ok_or_else(|| refuse("it has no gated shared expert"))?;
    let Some((streams, HcKind::Gated { rank })) = d.hc.map(|h| (h.streams, h.kind)) else {
        return Err(refuse("it has no gated hyper-connections"));
    };
    let u = u64::from;
    let (h, hd) = (u(d.hidden), u(g.head_dim));
    let q = u(g.heads) * hd * if g.out_gate == OutGate::Packed { 2 } else { 1 };
    let (kv, attn, wide) = (
        u(g.kv_heads) * hd,
        u(g.heads) * hd,
        u(streams) * u(d.hidden),
    );
    let (ff, e, sff, r) = (u(m.expert_ff), u(m.experts), u(shared.ff), u(rank));
    use GgmlType::{F32, Q8_0};
    use MtpLoad::{Card, Unread, Widened};
    use Role::{Attention, Head, HyperConnection, RoutedExperts, Router, SharedExpert};
    let t = |stem: &'static str, ty: GgmlType, dims: &[u64], load: MtpLoad| MtpTensor {
        stem,
        form: Some((ty, dims.to_vec())),
        load,
    };
    let unread = |stem: &'static str| MtpTensor {
        stem,
        form: None,
        load: Unread,
    };
    Ok(vec![
        t("attn_q.weight", Q8_0, &[h, q], Card(Attention)),
        t("attn_k.weight", Q8_0, &[h, kv], Card(Attention)),
        t("attn_v.weight", Q8_0, &[h, kv], Card(Attention)),
        t("attn_output.weight", Q8_0, &[attn, h], Card(Attention)),
        t("attn_q_norm.weight", F32, &[hd], Card(Attention)),
        t("attn_k_norm.weight", F32, &[hd], Card(Attention)),
        t("hc_attn_norm.weight", F32, &[wide], Card(HyperConnection)),
        t(
            "hc_attn_down.weight",
            Q8_0,
            &[wide, r],
            Card(HyperConnection),
        ),
        t("hc_attn_up.weight", Q8_0, &[r, wide], Card(HyperConnection)),
        t(
            "hc_attn_inject.weight",
            Q8_0,
            &[wide, u(streams)],
            Widened(HyperConnection),
        ),
        t("hc_ffn_norm.weight", F32, &[wide], Card(HyperConnection)),
        t(
            "hc_ffn_down.weight",
            Q8_0,
            &[wide, r],
            Card(HyperConnection),
        ),
        t("hc_ffn_up.weight", Q8_0, &[r, wide], Card(HyperConnection)),
        t(
            "hc_ffn_inject.weight",
            Q8_0,
            &[wide, u(streams)],
            Widened(HyperConnection),
        ),
        t("ffn_gate_inp.weight", F32, &[h, e], Card(Router)),
        t("ffn_gate_inp_shexp.weight", F32, &[h], Card(SharedExpert)),
        t("ffn_gate_shexp.weight", Q8_0, &[h, sff], Card(SharedExpert)),
        t("ffn_up_shexp.weight", Q8_0, &[h, sff], Card(SharedExpert)),
        t("ffn_down_shexp.weight", Q8_0, &[sff, h], Card(SharedExpert)),
        t(
            "ffn_gate_exps.weight",
            Q8_0,
            &[h, ff, e],
            Card(RoutedExperts),
        ),
        t("ffn_up_exps.weight", Q8_0, &[h, ff, e], Card(RoutedExperts)),
        t(
            "ffn_down_exps.weight",
            Q8_0,
            &[ff, h, e],
            Card(RoutedExperts),
        ),
        t(
            "nextn.eh_proj.weight",
            Q8_0,
            &[2 * h, h],
            Card(HyperConnection),
        ),
        t("nextn.enorm.weight", F32, &[h], Card(HyperConnection)),
        t("nextn.hnorm.weight", F32, &[wide], Card(HyperConnection)),
        t("nextn.hc_head_norm.weight", F32, &[wide], Card(Head)),
        t("nextn.hc_head_down.weight", Q8_0, &[wide, r], Card(Head)),
        t("nextn.hc_head_up.weight", Q8_0, &[r, wide], Card(Head)),
        unread("indexer.q_proj.weight"),
        unread("indexer.k_proj.weight"),
        unread("indexer.q_norm.weight"),
        unread("indexer.k_norm.weight"),
    ])
}

/// One tensor of the draft file as its header states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileTensor {
    pub name: String,
    pub shard: usize,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    pub nbytes: u64,
}

/// What a plan with an MTP draft is made from ([`PlanInputs::plan_mtp`]):
/// the draft's description, its file's tensors as a one-layer model on a
/// card of its own ([`MtpInputs::machine`]), and its store.
#[derive(Clone, Debug)]
pub struct MtpInputs {
    /// The layer, its head rows the list the head reads or the full head.
    pub draft: MtpDraft,
    /// [`mtp_tensors`] of `draft`.
    pub tensors: Vec<MtpTensor>,
    /// The draft's tensors in its file's order, as layer 0 of one — each
    /// [`MtpLoad::Card`] tensor in its role, every other one
    /// [`Role::Unused`] — then the tensors the load decodes, each under its
    /// derived name ([`mtp_widened`]): the widened ones in f32, the
    /// requantized ones in Q8_0; a merged hyper-connection tail's f32 inject
    /// and, held in Q8_0, the zero rows its split pads it with
    /// ([`mtp_split_pad`]).
    /// A row list adds none: its head reads the target's `output` in place.
    pub model: ModelTensors,
    /// One card with no bound and the target cards' granule: the draft's
    /// plan places everything on it and counts its uploads in its own heap.
    /// The bound is the target's card's, on the sum.
    pub machine: Machine,
    kv: MtpKv,
    /// The head's row → id map, one `u32` a vocabulary id whatever the head,
    /// so the plan with a row list is the plan with the full head.
    pub map_bytes: u64,
    /// The borrowed `output`'s form as [`MtpInputs::read`] read it from the
    /// target ([`mtp::head_kind`]): a K-quant head's walk quantizes its input
    /// rows, which the plan counts beside the arena
    /// ([`mtp_head_bytes`]). [`MtpInputs::from_parts`] reads no target,
    /// so it records the Q8_0 form.
    pub borrowed_head: mtp::BorrowedHead,
    /// The store walk's rows when the inputs name them
    /// ([`MtpInputs::asking`]); `None` leaves the plan to choose them from
    /// its room ([`StoreRows`], `choose_store_rows`).
    asked: Option<StoreRows>,
}

impl MtpInputs {
    /// These inputs with the store walk's rows named: the plan holds `rows`
    /// whatever its room, and refuses by name when the card cannot hold them.
    /// For a gate that pins one arena; a load leaves the rows to the plan.
    #[must_use]
    pub fn asking(mut self, rows: StoreRows) -> MtpInputs {
        self.asked = Some(rows);
        self
    }

    /// Card bytes the draft's program arena holds at `rows`:
    /// [`mtp_arena_bytes`] at the draft's vocabulary and its borrowed head's
    /// buffers ([`mtp_head_bytes`]). The one owner of the arena term:
    /// the reserve the target's expert rule spreads within
    /// ([`MtpInputs::draft_plan_at`]), the drafted plan's card bound and its
    /// [`MtpPlan::arena_bytes`] all take it from here.
    #[must_use]
    pub fn arena_bytes_at(&self, rows: StoreRows) -> u64 {
        mtp_arena_bytes_of(&self.draft, rows.rows())
            + mtp_head_bytes(
                self.borrowed_head,
                &self.draft.head_rows,
                (u64::from(self.draft.hidden), u64::from(self.draft.vocab)),
            )
    }

    /// The draft's plan at `ctx_max` positions on its own card
    /// ([`MtpInputs::machine`]), and the bytes it adds to the target's card:
    /// its granules, its store, the head's row map and its program's arena
    /// at `rows` ([`MtpInputs::arena_bytes_at`]). Refused by name when the
    /// plan keeps a routed expert off the card.
    fn draft_plan_at(&self, ctx_max: u64, rows: StoreRows) -> Result<(Plan<'_>, u64), PlaceError> {
        self.draft_plan_of(ctx_max, 1, rows)
    }

    /// [`MtpInputs::draft_plan_at`] for a load that serves `slots` resident
    /// sequences: the draft's store counts them all.
    fn draft_plan_of(
        &self,
        ctx_max: u64,
        slots: usize,
        rows: StoreRows,
    ) -> Result<(Plan<'_>, u64), PlaceError> {
        // The draft's own plan is a plan of its one layer, whose sequence is
        // its store; the rows its walks read are the target's `beside`.
        let terms = SeqTerms {
            layers: self.stores(),
            draft: None,
            beside: 0,
        };
        let kv = terms.slots_of(slots as u64);
        let draft = placement::plan_routed(
            &self.model,
            &self.machine,
            ctx_max,
            &kv,
            &PlanLevers::default(),
            RoutedRule::PerType(CardFormat::of_routed),
        )?;
        let held: u64 = draft.n_l.iter().sum();
        if held != self.model.experts {
            return Err(PlaceError::DraftExperts {
                held,
                experts: self.model.experts,
            });
        }
        let bytes = draft_card_bytes(&draft.cards[0], self.map_bytes) + self.arena_bytes_at(rows);
        Ok((draft, bytes))
    }

    /// The draft layer's store of one sequence ([`MtpKv`]), over its one
    /// layer.
    fn stores(&self) -> Stores<'_> {
        Stores {
            kv: &self.kv,
            count: self.model.layers,
        }
    }

    /// The bytes the draft adds to the target's card at `ctx_max` positions
    /// ([`MtpPlan::draft_card_bytes`] and its arena): the stage card's
    /// [`MTP_RESERVE`] row of a plan (b′) machine that runs the draft
    /// ([`machine_bp`]) for one sequence. Refused as [`PlanInputs::plan_mtp`]
    /// refuses the context and the draft's plan.
    pub fn card_bytes(&self, ctx_max: u64) -> Result<u64, PlaceError> {
        self.card_bytes_of(ctx_max, 1)
    }

    /// [`MtpInputs::card_bytes`] for a load that serves `slots` resident
    /// sequences: the reserve [`PlanInputs::plan_mtp_with_slots`] checks a
    /// plan (b′) machine for, from the one owner of both,
    /// [`MtpInputs::draft_plan_of`], at the arena a plan (b′) machine holds:
    /// the named rows, else [`StoreRows::Least`] ([`StoreWhy::Reserve`]).
    pub fn card_bytes_of(&self, ctx_max: u64, slots: usize) -> Result<u64, PlaceError> {
        if ctx_max == 0 || ctx_max > KERNEL_POSITIONS {
            return Err(PlaceError::Positions { ctx_max });
        }
        if slots == 0 {
            return Err(PlaceError::Slots { slots });
        }
        let rows = self.asked.unwrap_or(StoreRows::Least);
        self.draft_plan_of(ctx_max, slots, rows)
            .map(|(_, bytes)| bytes)
    }

    /// The MTP draft `draft` read against the target `target` that `inputs`
    /// describes (`mtp::mtp_of` for a standalone draft file, or
    /// `mtp::mtp_in_file` when `draft` is `target` itself carrying `blk.{n_trunk}.*`),
    /// its head scoring `rows`, its store in the target's cache layout
    /// ([`KvLayout::is_q8`]). Always borrows the target's resident `token_embd`
    /// and `output` (checked via [`PlanInputs::mtp_borrows`]); if a standalone
    /// draft file also carries `token_embd.weight` or `output.weight` (e.g.
    /// `mtp-Qwen4-35B-A3B-Q8_0.gguf`), those copies are left unread.
    pub fn read(
        draft: &Split,
        target: &Split,
        inputs: &PlanInputs,
        rows: HeadSet,
    ) -> Result<MtpInputs, PlaceError> {
        inputs.mtp_borrows()?;
        let in_file = mtp::is_in_file_split(draft, target);
        let spec = if in_file {
            mtp::mtp_in_file(target, &inputs.spec)?.ok_or_else(|| PlacementError::Metadata {
                key: "nextn_predict_layers".to_string(),
                detail: "target file carries no in-file qwen4exp MTP layer".to_string(),
            })?
        } else {
            mtp::mtp_of(draft, target, &inputs.spec)?
        };
        let d = match spec {
            DraftSpec::Mtp(d) => *d,
            DraftSpec::Block(_) => {
                return Err(PlacementError::Metadata {
                    key: "mtp draft".to_string(),
                    detail: "reads as a block draft, not an MTP layer".to_string(),
                }
                .into());
            }
        };
        if let HeadSet::List { digest, .. } = &rows {
            let want = vocab_sha256(target)?;
            if *digest != want {
                return Err(HeadRowsError::Digest {
                    what: "the list given".to_string(),
                    file: hex(digest),
                    target: hex(&want),
                }
                .into());
            }
        }
        let prefix = format!("blk.{}.", d.index);
        let file: Vec<FileTensor> = draft
            .iter_tensors()
            .filter(|(_, t)| {
                if in_file {
                    t.name.starts_with(&prefix)
                } else {
                    t.name != crate::arch::draft::EMBEDDING && t.name != crate::arch::draft::HEAD
                }
            })
            .map(|(shard, t)| FileTensor {
                name: t.name.clone(),
                shard,
                ty: t.ty,
                dims: t.dims.clone(),
                nbytes: t.nbytes,
            })
            .collect();
        let head = mtp::head_kind(target, inputs.spec.hidden, inputs.spec.vocab)?;
        if let (HeadSet::List { .. }, mtp::BorrowedHead::Site(ty), false) =
            (&rows, head, head.reads_rows())
        {
            return Err(super::head_list::no_row_list(ty).into());
        }
        Ok(MtpInputs::from_parts(
            MtpDraft {
                head_rows: rows,
                ..d
            },
            &file,
        )?
        .with_head(head)
        .with_kv_pair(inputs.kv.kv_pair()))
    }

    /// The inputs of `draft` over `file`, the draft file's tensors in its
    /// order. Refused by name: a tensor of [`mtp_tensors`] the program reads
    /// absent (an unread one may be), one of another type or shape, and a
    /// tensor the file holds that is none of them.
    pub fn from_parts(draft: MtpDraft, file: &[FileTensor]) -> Result<MtpInputs, PlacementError> {
        let mut tensors = mtp_tensors(&draft)?;
        let (Mixer::Gqa(g), Ffn::Moe(m)) = (&draft.layer.mixer, &draft.layer.ffn) else {
            return Err(PlacementError::Metadata {
                key: "mtp layer".to_string(),
                detail: "is not a routed GQA layer".to_string(),
            });
        };
        let index = draft.index;
        let hc_streams = draft.hc.map(|h| u64::from(h.streams)).unwrap_or(0);
        let hc_rank = draft
            .hc
            .and_then(|h| match h.kind {
                models::HcKind::Gated { rank } => Some(u64::from(rank)),
                _ => None,
            })
            .unwrap_or(0);
        let wide = hc_streams * u64::from(draft.hidden);
        // Merged `[hc_*_down | hc_*_inject]` weights (`conversion/qwen4exp.py`): when the draft
        // carries the merged tensor, upload it on the card and still reserve the widened f32
        // inject rows that open splits out of its tail, and the zero rows the split pads a
        // Q8_0 one with ([`mtp_split_rows`]).
        let mut merged_widened: Vec<(&'static str, &'static str, Vec<u64>)> = Vec::new();
        for (merged, down, inject) in [
            (
                "hc_attn_down_inject.weight",
                "hc_attn_down.weight",
                "hc_attn_inject.weight",
            ),
            (
                "hc_ffn_down_inject.weight",
                "hc_ffn_down.weight",
                "hc_ffn_inject.weight",
            ),
        ] {
            let merged_name = format!("blk.{index}.{merged}");
            if file.iter().any(|f| f.name == merged_name) {
                tensors.retain(|t| t.stem != down && t.stem != inject);
                tensors.push(MtpTensor {
                    stem: merged,
                    form: Some((GgmlType::Q8_0, vec![wide, hc_rank + hc_streams])),
                    load: MtpLoad::Card(Role::HyperConnection),
                });
                merged_widened.push((merged, inject, vec![wide, hc_streams]));
            }
        }
        let mut scales = Vec::new();
        for t in &mut tensors {
            let Some(f) = file.iter().find(|f| f.name == t.name(index)) else {
                continue;
            };
            let Some((ty, _)) = &mut t.form else {
                continue;
            };
            match (*ty, f.ty, t.load) {
                (GgmlType::Q8_0, GgmlType::BF16, MtpLoad::Card(role))
                    if role != Role::RoutedExperts =>
                {
                    *ty = f.ty
                }
                (GgmlType::Q8_0, GgmlType::BF16, MtpLoad::Card(Role::RoutedExperts)) => {
                    *ty = f.ty;
                    t.load = MtpLoad::RequantQ8(Role::RoutedExperts);
                }
                (
                    GgmlType::Q8_0,
                    GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K,
                    MtpLoad::Card(role),
                ) => {
                    *ty = f.ty;
                    t.load = MtpLoad::RequantQ8(role);
                }
                (
                    GgmlType::Q8_0,
                    GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K,
                    MtpLoad::Widened(_),
                ) => {
                    *ty = f.ty;
                }
                (GgmlType::F32, GgmlType::BF16, MtpLoad::Card(Role::Router))
                | (GgmlType::F32, GgmlType::BF16, MtpLoad::Card(Role::SharedExpert)) => *ty = f.ty,
                (GgmlType::Q8_0, GgmlType::FP8_B128, MtpLoad::Card(Role::RoutedExperts)) => {
                    *ty = f.ty
                }
                (GgmlType::Q8_0, GgmlType::F32, MtpLoad::Widened(role)) => {
                    *ty = f.ty;
                    t.load = MtpLoad::Card(role);
                }
                (GgmlType::Q8_0, GgmlType::NVFP4, MtpLoad::Card(Role::RoutedExperts)) => {
                    *ty = f.ty;
                    let stem = match t.stem {
                        "ffn_gate_exps.weight" => "ffn_gate_exps.scale",
                        "ffn_up_exps.weight" => "ffn_up_exps.scale",
                        "ffn_down_exps.weight" => "ffn_down_exps.scale",
                        _ => {
                            return Err(PlacementError::Tensor {
                                name: f.name.clone(),
                                detail: "is not a routed MTP stack".to_string(),
                            });
                        }
                    };
                    scales.push(MtpTensor {
                        stem,
                        form: Some((GgmlType::F32, vec![u64::from(m.experts)])),
                        load: MtpLoad::Card(Role::Unread),
                    });
                }
                _ => {}
            }
        }
        tensors.extend(scales);
        let layer = Some(0);
        let mut model = Vec::with_capacity(file.len() + 3);
        for f in file {
            let Some(t) = tensors.iter().find(|t| t.name(index) == f.name) else {
                return Err(PlacementError::Tensor {
                    name: f.name.clone(),
                    detail: "is in the draft file and is none of the MTP layer's".to_string(),
                });
            };
            if let Some((ty, dims)) = &t.form
                && (f.ty != *ty || f.dims != *dims)
            {
                return Err(PlacementError::Tensor {
                    name: f.name.clone(),
                    detail: format!(
                        "is {} {:?}; the MTP layer's program reads {ty} {dims:?}",
                        f.ty, f.dims
                    ),
                });
            }
            model.push(ModelTensor {
                name: f.name.clone(),
                shard: f.shard,
                layer,
                role: match t.load {
                    MtpLoad::Card(role) => role,
                    MtpLoad::Widened(_) | MtpLoad::RequantQ8(_) | MtpLoad::Unread => Role::Unused,
                },
                ty: f.ty,
                dims: f.dims.clone(),
                file_bytes: f.nbytes,
                gathered_rows: None,
            });
        }
        if let Some(t) = tensors
            .iter()
            .filter(|t| t.load != MtpLoad::Unread)
            .find(|t| !file.iter().any(|f| f.name == t.name(index)))
        {
            return Err(PlacementError::Tensor {
                name: t.name(index),
                detail: "is not in the draft file".to_string(),
            });
        }
        for t in &tensors {
            match (t.load, &t.form) {
                (MtpLoad::Widened(role), Some((_, dims))) => {
                    let values: u64 = dims.iter().product();
                    model.push(ModelTensor {
                        name: mtp_widened(index, t.stem),
                        shard: 0,
                        layer,
                        role,
                        ty: GgmlType::F32,
                        dims: dims.clone(),
                        file_bytes: values * 4,
                        gathered_rows: None,
                    });
                }
                (MtpLoad::RequantQ8(role), Some((_, dims))) => {
                    let values: u64 = dims.iter().product();
                    model.push(ModelTensor {
                        name: mtp_widened(index, t.stem),
                        shard: 0,
                        layer,
                        role,
                        ty: GgmlType::Q8_0,
                        dims: dims.clone(),
                        file_bytes: (values / 32) * 34,
                        gathered_rows: None,
                    });
                }
                _ => {}
            }
        }
        for (merged, stem, dims) in merged_widened {
            let values: u64 = dims.iter().product();
            model.push(ModelTensor {
                name: mtp_widened(index, stem),
                shard: 0,
                layer,
                role: Role::HyperConnection,
                ty: GgmlType::F32,
                dims,
                file_bytes: values * 4,
                gathered_rows: None,
            });
            // Held in Q8_0 planes — the file's own or a K-quant's requantized — the merged
            // tensor keeps every row through the split, padded to whole 16s.
            let q8 = tensors.iter().any(|t| {
                t.stem == merged
                    && matches!(
                        (t.load, &t.form),
                        (MtpLoad::RequantQ8(_), _) | (MtpLoad::Card(_), Some((GgmlType::Q8_0, _)))
                    )
            });
            let rows = hc_rank + hc_streams;
            let pad = mtp_split_rows(rows) - rows;
            if q8 && pad > 0 {
                model.push(ModelTensor {
                    name: mtp_split_pad(index, merged),
                    shard: 0,
                    layer,
                    role: Role::HyperConnection,
                    ty: GgmlType::Q8_0,
                    dims: vec![wide, pad],
                    file_bytes: (wide * pad / 32) * 34,
                    gathered_rows: None,
                });
            }
        }
        let map_bytes = u64::from(draft.vocab) * runtime::stores::U32_BYTES;
        let (experts, experts_used) = (u64::from(m.experts), u64::from(m.top_k));
        let kv = MtpKv {
            kv_heads: g.kv_heads as usize,
            head_dim: g.head_dim as usize,
            kv: KvPair::F16,
        };
        Ok(MtpInputs {
            draft,
            tensors,
            model: ModelTensors {
                tensors: model,
                layers: 1,
                experts,
                experts_used,
                bf16_words: if file
                    .iter()
                    .filter(|t| {
                        t.name.ends_with(".ffn_gate_inp.weight")
                            || t.name.ends_with(".ffn_gate_inp_shexp.weight")
                    })
                    .all(|t| t.ty == GgmlType::BF16)
                {
                    |_| true
                } else {
                    |t| t.role != Role::Router && !t.name.ends_with(".ffn_gate_inp_shexp.weight")
                },
                // The draft's load files tensors it decodes itself beside the ones it uploads, so
                // its plan's rows are not what a slab would hold.
                dense_slab: None,
            },
            machine: draft_machine(),
            kv,
            map_bytes,
            borrowed_head: mtp::BorrowedHead::Q8_0,
            asked: None,
        })
    }

    /// [`MtpInputs`] with its borrowed head's form `head`: the one record
    /// [`MtpInputs::read`] adds over [`MtpInputs::from_parts`], which reads
    /// no target.
    fn with_head(mut self, head: mtp::BorrowedHead) -> MtpInputs {
        self.borrowed_head = head;
        self
    }

    /// The same inputs with the draft's store in `kv` (the target's cache layout).
    fn with_kv_pair(mut self, kv: KvPair) -> MtpInputs {
        self.kv.kv = kv;
        self
    }

    /// Storage format of the draft's store (`KvPair`, matching the target).
    #[must_use]
    pub const fn kv_pair(&self) -> KvPair {
        self.kv.kv
    }

    /// Whether the draft's store is in q8_0's layout.
    #[must_use]
    pub const fn kv_q8(&self) -> bool {
        matches!(
            self.kv.kv,
            KvPair {
                k: KvSideFmt::Q8_0,
                v: KvSideFmt::Q8_0,
            }
        )
    }
}

/// The draft's own machine: one card of no bound with the workstation's
/// granule, running its one layer and its head; no host tier.
fn draft_machine() -> Machine {
    Machine {
        cards: vec![Card {
            name: "mtp draft".to_string(),
            tier_leg: None,
            device: None,
            usable_bytes: u64::MAX,
            context_bytes: 0,
            scratch_bytes: 0,
            margin_bytes: 0,
            granule_bytes: GRANULE,
            free_bytes: None,
            held_by: None,
            layers: 0..1,
            head: true,
            token_embedding: false,
            reserve_only: false,
            reserves: Vec::new(),
        }],
        tiers: Vec::new(),
        nodes: vec![Node {
            host: Host {
                usable_bytes: 0,
                reserves: Vec::new(),
            },
            unified: None,
        }],
    }
}

/// The MTP layer's store: every position's K and V
/// (`runtime::stores::kv_plane_bytes`), in the target's cache layout (`q8`,
/// [`KvLayout::is_q8`]). The draft program reads the target's rope table
/// and allocates none of its own, so the stage rows stay the trait's
/// default.
#[derive(Clone, Copy, Debug)]
struct MtpKv {
    kv_heads: usize,
    head_dim: usize,
    kv: KvPair,
}

impl KvBytes for MtpKv {
    fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
        if layer != 0 {
            return 0;
        }
        let head = self.head_dim as u64;
        let kb = self.kv.k.row_bytes(head).unwrap_or(head * F16_BYTES);
        let vb = self.kv.v.row_bytes(head).unwrap_or(head * F16_BYTES);
        kv_plane_bytes_pair(self.kv_heads, kb, vb, ctx_max)
    }
}

#[cfg(test)]
mod tests {
    use models::{
        Act, Arch, ChatSpec, DeltaKind, DeltaRule, GdnGate, Gqa, KHeadMap, LayerSpec, Residual,
        Rope, RopeMode,
    };

    use super::{
        DELTA_VERIFY_ROWS, Ffn, Kind, KvBytes, KvLayout, KvPair, Mixer, ModelSpec, OutGate,
        PASS_ROWS, PlaceError, PlacementError, delta_carry_bytes, delta_lane_bytes,
        delta_record_bytes, gdn_bytes, ple_ring_bytes, recurrent_bytes, refuse_other_program,
    };

    /// A GQA mixer of `kv_heads` key heads of 256 values, rotating `rope_dims` values of
    /// each, a plane of every position.
    fn gqa(kv_heads: u32, rope_dims: u32) -> Mixer {
        Mixer::Gqa(Gqa {
            heads: kv_heads,
            kv_heads,
            head_dim: 256,
            value_dim: 256,
            rope: Rope {
                mode: RopeMode::Imrope {
                    sections: [0, 0, 0, 0],
                },
                dims: rope_dims,
                base: 1e7,
                yarn: None,
                factors: false,
            },
            qk_norm: false,
            o_norm: false,
            out_gate: OutGate::None,
            select: None,
            window: None,
            sinks: false,
            value_scale: None,
        })
    }

    /// A GDN mixer of 2 key heads and 4 value heads of 128 values, a 4-tap conv.
    fn gdn() -> Mixer {
        Mixer::DeltaRule(DeltaRule {
            kind: DeltaKind::Gdn {
                khead_map: KHeadMap::Tiled,
                gate: GdnGate::Silu,
            },
            k_heads: 2,
            v_heads: 4,
            d: 128,
            conv: 4,
        })
    }

    /// The description of `arch`'s file with one dense layer for each of `mixers`, on a plain
    /// residual.
    fn plain(arch: Arch, mixers: Vec<Mixer>) -> ModelSpec {
        ModelSpec {
            arch,
            hidden: 256,
            vocab: 2,
            ctx_train: 8,
            rms_eps: 1e-6,
            layers: mixers
                .into_iter()
                .map(|mixer| LayerSpec {
                    mixer,
                    ffn: Ffn::Dense {
                        ff: 1,
                        act: Act::SwiGlu { limit: None },
                    },
                    residual: Residual::Plain,
                    extras: Vec::new(),
                })
                .collect(),
            mtp: Vec::new(),
            hc: None,
            engram: None,
            encoder: None,
            logit_epilogue: None,
            chat: ChatSpec {
                pre: String::new(),
                template: None,
                tools: None,
                reasoning: None,
            },
            loop_: None,
        }
    }

    /// Qwen3.8's layers by kind (the sizes themselves are
    /// `runtime::stores`'s, pinned there): a GDN layer's state lane and its
    /// stamp, verify record, conv ring and carry, the PLE ring beside it on its layer, an attention layer's K/V and
    /// pooled keys at a context of whole pools and one past and its raw key ring.
    #[test]
    fn qwen38_layer_bytes() {
        let kv = KvLayout {
            kinds: vec![Kind::DeltaRule, Kind::DeltaRule, Kind::Attention],
            replay: runtime::stores::DELTA_REPLAY_BYTES,
            recurrent: recurrent_bytes(48, 16, 128, 4)
                + delta_lane_bytes(48, 128, 1)
                + delta_record_bytes(48, 128, DELTA_VERIFY_ROWS)
                + delta_carry_bytes(48, 16, 128),
            copy: recurrent_bytes(48, 16, 128, 4) + delta_carry_bytes(48, 16, 128),
            ple: Some((1, ple_ring_bytes(4, 3, 4, 2560))),
            kv_heads: 2,
            head_dim: 256,
            select: Some((128, vec![0, 0, 4])),
            top_k: 2048,
            kv: KvPair::F16,
            rooms: None,
            rope_row: 64 * 4,
        };
        assert_eq!(kv.layer_bytes(0, 4096), 3_596_288 + 294_916 + 530_448);
        assert_eq!(
            kv.layer_bytes(1, 4096),
            3_596_288 + 294_916 + 530_448 + 696_320
        );
        assert_eq!(kv.layer_bytes(2, 4096), 4096 * 2048 + 1024 * 256 + 2816);
        assert_eq!(kv.layer_bytes(2, 4097), 4097 * 2048 + 1025 * 256 + 2816);
        assert_eq!(kv.layer_bytes(3, 4096), 0);
    }

    /// The inputs of a qwen4exp header whose routed stacks are `dims` of Q4_K.
    fn ring_inputs(dims: [u64; 3]) -> super::PlanInputs {
        use crate::arch::qwen35moe::hparams::tests::{keys, tensors};
        use crate::arch::synthetic::{Ty, V, header_typed};
        use crate::placement::workstation::HostRead;

        let typed: Vec<_> = tensors()
            .into_iter()
            .map(|(n, d)| {
                if n.contains(".ffn_") && n.ends_with("_exps.weight") {
                    (n, dims.to_vec(), Ty::Iq2Xxs)
                } else if n.ends_with(".attn_q.weight") {
                    (n, vec![64, 128], Ty::F32)
                } else {
                    (n, d, Ty::F32)
                }
            })
            .collect();
        let pre = [("tokenizer.ggml.pre", V::Str("qwen35"))];
        let path = header_typed("q4x-ring", "qwen4exp", &keys(), &pre, &typed);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let inputs =
            super::PlanInputs::describe_in(&split, (u64::MAX, HostRead::Given)).expect("describes");
        let _ = std::fs::remove_file(&path);
        inputs
    }

    /// A load that asks holds every trunk layer's bf16 downs and ups in Q8_0 planes and nothing
    /// else: the injects, the norms and the head's own mix keep their formats, and a file that holds
    /// the matrices in another type has none to ask for. Mutant: the type left out of the rule (the
    /// f32 file's count is not 0), or an inject taken (its format is `Q8_0Planes`).
    #[test]
    fn a_load_asks_for_its_bf16_bottlenecks_in_q8_0_planes() {
        use crate::placement::{CardFormat, Role};
        use gguf::GgmlType;

        let mut inputs = ring_inputs([256, 1, 8]);
        assert_eq!(
            inputs.bottlenecks_in_q8(),
            0,
            "the header holds them in f32"
        );
        let mixes = |name: &str| name.contains("hc_") && !name.contains("norm");
        for t in &mut inputs.model.tensors {
            if mixes(&t.name) {
                t.ty = GgmlType::BF16;
            }
        }
        let before: Vec<_> = inputs
            .model
            .tensors
            .iter()
            .map(|t| inputs.model.card_format(t))
            .collect();
        assert_eq!(inputs.bottlenecks_in_q8(), 4 * inputs.model.layers);
        for (t, was) in inputs.model.tensors.iter().zip(before) {
            let asked = t.layer.is_some()
                && ["_down.weight", "_up.weight"]
                    .iter()
                    .any(|end| t.name.contains(".hc_") && t.name.ends_with(end));
            let want = if asked {
                assert_eq!(was, Some(CardFormat::Bf16Raw), "{}", t.name);
                assert_eq!(t.role, Role::HyperBottleneck, "{}", t.name);
                Some(CardFormat::Q8_0Planes)
            } else {
                was
            };
            assert_eq!(inputs.model.card_format(t), want, "{}", t.name);
        }
        assert_eq!(inputs.bottlenecks_in_q8(), 0, "they are asked for once");
    }

    /// Where the ring's floor leaves the card no routed expert (every plan of these 8-expert
    /// stacks, the card experts' own under [`super::Experts::Host`]), the expert stream's ring is
    /// the plan's last term, out of what every other term left: a load that streams (its machine
    /// sets the lane's staging aside) plans the very experts of the same load without the ring,
    /// counts a ring of the largest half whose bytes fit the headroom less the margin
    /// (`ring_bytes_at`, one more slot's ring does not fit) and no more host experts than a layer
    /// leaves, takes it out of the headroom, and holds the stream's ring buffers to the term's
    /// halves (`ring_cap_bytes`). A load that does not stream counts none.
    ///
    /// FAIL-first: a plan with no ring term has `ring_bytes` 0 and leaves the stream's ring the
    /// card's whole margin, which is the 1.85–2.15 GB a Qwen3.8 first prompt made past its plan.
    #[test]
    fn the_ring_is_planned_last_from_what_the_experts_leave() {
        use crate::arch::names::routed_stacks;
        use crate::arch::place_hybrid::{ring_route_bytes, ring_slot_bytes};
        use crate::placement::PlanLevers;
        use crate::placement::workstation::{self, A6000};

        // An expert of 4,096 rows of 4,096 values: 9,437,184 B of Q4_K a stack.
        let inputs = ring_inputs([4096, 4096, 8]);
        let ub = 512;
        let slot = ring_slot_bytes(&inputs.model, routed_stacks, inputs.model.experts).unwrap();
        let n_used = 2;
        let slots = ub * n_used;
        let levers = PlanLevers {
            card_budget_bytes: bloomery_levers::CardBudget::default(),
            ..PlanLevers::default()
        };
        let base = super::machine_for_experts(
            A6000,
            super::Stack::q8_blocks32(inputs.model.layers),
            ub,
            super::Experts::Card,
        );
        let mut streaming = base.clone();
        workstation::reserve_stream_staging(&mut streaming, slot);
        for experts in [super::Experts::Host, super::Experts::Card] {
            // A card that holds every expert, and one a layer's stacks past.
            for usable in [base.cards[0].usable_bytes, 400 << 20, 700 << 20] {
                let (mut plain, mut ring) = (base.clone(), streaming.clone());
                plain.cards[0].usable_bytes = usable;
                ring.cards[0].usable_bytes = usable;
                let (Ok(a), Ok(b)) = (
                    inputs.plan_with(&plain, (4096, ub), &levers, experts),
                    inputs.plan_with(&ring, (4096, ub), &levers, experts),
                ) else {
                    continue;
                };
                let label = format!("{experts:?} on {usable} B");
                // The experts are the plan's without the ring.
                assert_eq!(a.n_l, b.n_l, "{label}: the experts a layer");
                assert_eq!(a.cards[0].experts, b.cards[0].experts, "{label}");
                assert_eq!(a.cards[0].expert_bytes, b.cards[0].expert_bytes, "{label}");
                assert_eq!(a.host.experts, b.host.experts, "{label}");
                // No ring on a load that does not stream.
                assert_eq!(
                    (a.cards[0].ring_bytes, a.cards[0].ring_half),
                    (0, 0),
                    "{label}"
                );
                assert_eq!(super::ring_cap_bytes(&a, ub, &inputs), None, "{label}");
                let t = &b.cards[0];
                if b.host.experts == 0 {
                    assert_eq!(t.ring_bytes, 0, "{label}: nothing to stream, no ring");
                    continue;
                }
                let max_half = (0..inputs.model.layers)
                    .map(|l| b.host_experts(l).unwrap())
                    .max()
                    .unwrap();
                let margin = b.machine.cards[0].margin_bytes;
                let room =
                    u64::try_from(a.cards[0].headroom_bytes - i128::from(margin)).unwrap_or(0);
                let at = |h| super::ring_bytes_at(slot, slots, h);
                let want = (0..=max_half).rev().find(|&h| at(h) <= room).unwrap();
                assert_eq!(t.ring_half, want, "{label}: the largest half that fits");
                if want > 0 {
                    assert_eq!(
                        t.ring_bytes,
                        at(want),
                        "{label}: the term is the ring's bytes"
                    );
                    assert_eq!(
                        t.ring_bytes,
                        2 * want * slot + ring_route_bytes(slots as usize, want as usize),
                        "{label}"
                    );
                    assert!(want == max_half || at(want + 1) > room, "{label}: largest");
                    assert_eq!(
                        super::ring_cap_bytes(&b, ub, &inputs),
                        Some(2 * want * slot),
                        "{label}: the stream's ring buffers are held to the term's halves"
                    );
                } else {
                    assert_eq!(t.ring_bytes, 0, "{label}");
                    assert_eq!(super::ring_cap_bytes(&b, ub, &inputs), Some(0), "{label}");
                }
                assert_eq!(
                    t.headroom_bytes,
                    a.cards[0].headroom_bytes - i128::from(t.ring_bytes),
                    "{label}: out of the headroom"
                );
                assert!(t.bytes() <= a.cards[0].bytes() + t.ring_bytes, "{label}");
            }
        }
        // A card with room for exactly `h` slots a half past every other term plans a half of
        // `h`: the ring takes what the margin-less headroom holds, no more.
        let wide = inputs
            .plan_with(&streaming, (4096, ub), &levers, super::Experts::Host)
            .unwrap();
        let used = streaming.cards[0].usable_bytes
            - u64::try_from(wide.cards[0].headroom_bytes).unwrap()
            - wide.cards[0].ring_bytes;
        let margin = streaming.cards[0].margin_bytes;
        for h in [1u64, 3, 7] {
            let mut tight = streaming.clone();
            tight.cards[0].usable_bytes = used + margin + super::ring_bytes_at(slot, slots, h) + 1;
            let plan = inputs
                .plan_with(&tight, (4096, ub), &levers, super::Experts::Host)
                .unwrap();
            assert_eq!(plan.cards[0].ring_half, h, "room for {h} slots a half");
            assert_eq!(
                plan.cards[0].ring_bytes,
                super::ring_bytes_at(slot, slots, h)
            );
            assert!(plan.cards[0].bytes() < tight.cards[0].usable_bytes - margin);
        }
        // The headline: with every expert on the host the card has room for a ring of the
        // widest half a layer leaves.
        let mut host = streaming.clone();
        host.cards[0].usable_bytes = base.cards[0].usable_bytes;
        let plan = inputs
            .plan_with(&host, (4096, ub), &levers, super::Experts::Host)
            .unwrap();
        assert!(
            plan.cards[0].ring_half > 0,
            "a ring is planned beside no card expert"
        );
        assert_eq!(
            plan.cards[0].ring_half, 8,
            "every host expert of a layer fits a half"
        );
    }

    /// The inputs of a qwen4exp header of Qwen3.8's router and widest routed expert: 512 experts,
    /// 10 a token, a gate and an up of 2,560 × 640 Q4_K and a down of 640 × 2,560 Q8_0
    /// (921,600 + 921,600 + 1,740,800 B, the file's ring slot).
    fn ring_floor_inputs() -> super::PlanInputs {
        use crate::arch::qwen35moe::hparams::tests::{keys, tensors};
        use crate::arch::synthetic::{Ty, V, header_typed};
        use crate::placement::workstation::HostRead;

        let typed: Vec<_> = tensors()
            .into_iter()
            .map(|(n, d)| {
                if n.ends_with(".ffn_down_exps.weight") {
                    (n, vec![640, 2560, 512], Ty::Q8_0)
                } else if n.contains(".ffn_") && n.ends_with("_exps.weight") {
                    (n, vec![2560, 640, 512], Ty::Q4K)
                } else if n.ends_with(".attn_q.weight") {
                    (n, vec![64, 128], Ty::F32)
                } else if n == "output.weight" {
                    // A head of the embedding's width, so a two-slot plan's pass heads
                    // (`placement::heads`) have a form to size.
                    (n, vec![64, 1024], Ty::Q8_0)
                } else {
                    (n, d, Ty::F32)
                }
            })
            .collect();
        let kv: Vec<_> = keys()
            .into_iter()
            .map(|(k, v)| match k {
                "expert_count" => (k, V::U32(512)),
                "expert_used_count" => (k, V::U32(10)),
                _ => (k, v),
            })
            .collect();
        let pre = [("tokenizer.ggml.pre", V::Str("qwen35"))];
        let path = header_typed("q4x-ring-floor", "qwen4exp", &kv, &pre, &typed);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let inputs =
            super::PlanInputs::describe_in(&split, (u64::MAX, HostRead::Given)).expect("describes");
        let _ = std::fs::remove_file(&path);
        inputs
    }

    /// A Qwen3.8 load that streams reserves the ring's floor before its experts, by the one ring
    /// rule: on the 3090 at a full ubatch with host experts left, the plan counts a ring of
    /// [`RING_FLOOR_HALF`] slots a half, its term the ring's bytes there (`ring_bytes_at`), and
    /// places the experts of the same load with those bytes reserved beside its own: the plan
    /// without the ring less the experts the floor displaced. The greedy expert fit leaves less
    /// than the next slot's ring, so the ring is the floor. A plan that holds every expert on the
    /// card streams nothing and is the same plan on a machine that does not stream.
    ///
    /// FAIL-first: a floor of 0 plans the ring last from what a greedy expert fit leaves, a half of
    /// 0, and the load loses `split`.
    #[test]
    fn the_ring_floor_is_reserved_before_the_experts() {
        use crate::arch::names::routed_stacks;
        use crate::arch::place_hybrid::{ring_route_bytes, ring_slot_bytes};
        use crate::placement::PlanLevers;
        use crate::placement::workstation::{self, RTX_3090};

        let inputs = ring_floor_inputs();
        let (ctx, ub) = (8192, 4096);
        let slot = ring_slot_bytes(&inputs.model, routed_stacks, inputs.model.experts).unwrap();
        assert_eq!(slot, 921_600 + 921_600 + 1_740_800, "the file's ring slot");
        let levers = PlanLevers {
            card_budget_bytes: bloomery_levers::CardBudget::default(),
            ..PlanLevers::default()
        };
        let plain = super::machine_for_experts(
            RTX_3090,
            super::Stack::q8_blocks32(inputs.model.layers),
            ub,
            super::Experts::Card,
        );
        let mut streaming = plain.clone();
        workstation::reserve_stream_staging(&mut streaming, slot);
        let slots = inputs.ring_slots(&streaming.cards[0], ub).unwrap();
        let plan = |m| inputs.plan_with(m, (ctx, ub), &levers, super::Experts::Card);

        // The card holds every expert: nothing streams, the same plan as a load that does not.
        let (a, b) = (plan(&plain).unwrap(), plan(&streaming).unwrap());
        assert_eq!(b.host.experts, 0, "a 3090 holds this file's every expert");
        assert_eq!(format!("{:?}", a.cards), format!("{:?}", b.cards));
        assert_eq!(a.n_l, b.n_l);

        // A card of room for about a quarter of the experts past every other term.
        let rest = a.cards[0].bytes() - a.cards[0].expert_bytes;
        let usable = rest + plain.cards[0].margin_bytes + (2 << 30);
        let (mut plain, mut streaming) = (plain.clone(), streaming.clone());
        plain.cards[0].usable_bytes = usable;
        streaming.cards[0].usable_bytes = usable;
        let (a, b) = (plan(&plain).unwrap(), plan(&streaming).unwrap());
        assert!(
            a.cards[0].experts > 0 && a.host.experts > 0,
            "card and host experts"
        );
        assert_eq!((a.cards[0].ring_bytes, a.cards[0].ring_half), (0, 0));
        let cap = (0..inputs.model.layers)
            .map(|l| a.host_experts(l).unwrap())
            .max()
            .unwrap();
        assert!(cap > super::RING_FLOOR_HALF, "{cap} host experts a layer");

        let floor = super::ring_bytes_at(slot, slots, super::RING_FLOOR_HALF);
        assert_eq!(
            floor,
            2 * super::RING_FLOOR_HALF * slot
                + ring_route_bytes(slots as usize, super::RING_FLOOR_HALF as usize)
        );
        let t = &b.cards[0];
        assert_eq!(t.ring_half, super::RING_FLOOR_HALF, "the ring is the floor");
        assert_eq!(
            t.ring_bytes, floor,
            "the term is the ring's bytes at the floor"
        );
        assert_eq!(
            super::ring_cap_bytes(&b, ub, &inputs),
            Some(2 * super::RING_FLOOR_HALF * slot),
            "the stream's ring buffers are held to the floor's halves"
        );
        // The experts are the plan's with the floor's bytes reserved beside its own.
        let reserved = inputs
            .target(
                &streaming,
                (ctx, ub),
                &levers,
                super::Experts::Card,
                super::Beside::reserve(floor),
            )
            .unwrap();
        assert_eq!(b.n_l, reserved.n_l, "the experts a layer");
        assert_eq!(t.experts, reserved.cards[0].experts);
        assert_eq!(t.expert_bytes, reserved.cards[0].expert_bytes);
        assert_eq!(b.host.experts, reserved.host.experts);
        assert_eq!(
            t.headroom_bytes,
            reserved.cards[0].headroom_bytes - i128::from(floor),
            "out of the headroom the reserve kept"
        );
        // The floor came out of the card's experts, not the slack the greedy fit leaves.
        let displaced = a.cards[0].expert_bytes - t.expert_bytes;
        let slack =
            u64::try_from(a.cards[0].headroom_bytes - i128::from(plain.cards[0].margin_bytes))
                .unwrap();
        assert!(
            slack < floor,
            "the greedy fit leaves {slack} B, under the floor"
        );
        assert!(
            displaced >= floor - slack,
            "{displaced} B of experts make way for {floor} B of ring"
        );
        assert_eq!(
            a.host.experts + a.cards[0].experts,
            b.host.experts + t.experts
        );
        assert!(t.bytes() <= usable - plain.cards[0].margin_bytes);

        // Every plan path that streams counts the same floor: two resident sequences.
        let two = inputs
            .plan_with_slots(&streaming, (ctx, ub), &levers, super::Experts::Card, 2)
            .unwrap();
        assert_eq!(two.cards[0].ring_half, super::RING_FLOOR_HALF);
        assert_eq!(two.cards[0].ring_bytes, floor);
    }

    /// The graphs a load captures past its load reading are a term of its plan, reserved before
    /// the experts, derived from the plan's own slots ([`CaptureRule::of`]): two slots of a lookup
    /// draft (verify passes of 2 rows, no walk) that capture their rounds (2 rows a slot in passes
    /// of 8 rows) count [`LoadCaptures::card_bytes`] at the program's nodes in the stage card's
    /// graphs term, the card's experts making way, and a reading that made every planned term holds
    /// within the plan's count; one slot of it counts its verify pass alone; one plain slot counts
    /// none, its plan the plan of no rule byte for byte. The drafted plans' term is
    /// `slots::the_drafted_slots_graphs_are_a_term`.
    ///
    /// FAIL-first: without the term, the reading after the captures (the plan's every term made,
    /// and the graphs) is past the plan's count by the graphs' bytes, the red of the two-slot gate
    /// load's first prompt.
    #[test]
    fn the_graphs_past_the_load_reading_are_planned() {
        use crate::placement::PlanLevers;
        use crate::placement::card_made::{CardMade, CardPhase};
        use crate::placement::graphs::{
            CaptureArm, CaptureRule, DraftCaptures, GraphNodes, LoadCaptures, graph_bytes,
        };
        use crate::placement::workstation::{CONTEXT_SELF, RTX_3090};
        use crate::placement::{CardTotals, Machine};

        let mut inputs = ring_floor_inputs();
        let ub = 4096;
        let levers = PlanLevers {
            card_budget_bytes: bloomery_levers::CardBudget::default(),
            ..PlanLevers::default()
        };
        let mut machine = super::machine_for_experts(
            RTX_3090,
            super::Stack::q8_blocks32(inputs.model.layers),
            ub,
            super::Experts::Card,
        );
        fn plan<'a>(
            inputs: &'a super::PlanInputs,
            m: &'a Machine,
            levers: &PlanLevers,
            slots: usize,
        ) -> crate::placement::Plan<'a> {
            inputs
                .plan_with_slots(m, (8192, 4096), levers, super::Experts::Card, slots)
                .unwrap()
        }
        // A card of room for part of the experts past every other term, so the term moves them.
        let full = plan(&inputs, &machine, &levers, 2);
        let rest = full.cards[0].bytes() - full.cards[0].expert_bytes;
        machine.cards[0].usable_bytes = rest + machine.cards[0].margin_bytes + (2 << 30);
        let none = plan(&inputs, &machine, &levers, 2);
        assert!(none.cards[0].experts > 0 && none.host.experts > 0);
        assert_eq!(none.cards[0].graph_bytes, 0, "no captures, no term");
        let (none_t, none_all) = (
            none.cards[0].clone(),
            none.host.experts + none.cards[0].experts,
        );

        const LOOKUP: CaptureArm = CaptureArm {
            draft: Some(DraftCaptures {
                verify_rows: 2,
                walks: 0,
            }),
            rows: 2,
            one_pass: true,
        };
        let rule = CaptureRule {
            drafted: LOOKUP,
            undrafted: LOOKUP,
            limits: (8, 8),
        };
        let nodes = GraphNodes {
            pass: super::PASS_LAYER_NODES * inputs.spec.layers.len() as u64,
            walk: super::WALK_NODES,
        };
        let granule = machine.cards[0].granule_bytes;
        inputs.captures = Some(rule);
        let want = rule.of(2, false, 8192).card_bytes(nodes, granule).unwrap();
        assert_eq!(
            want,
            ((2 + 8 + 1) * graph_bytes(nodes.pass)).next_multiple_of(granule.get()),
            "2 verify passes, 8 round passes and slot 1's step"
        );
        let two = plan(&inputs, &machine, &levers, 2);
        let t = &two.cards[0];
        assert_eq!(t.graph_bytes, want, "the term is the captures' bytes");
        assert_eq!(
            t.prompt_bytes, none_t.prompt_bytes,
            "the heads stay the prompt term"
        );
        assert!(t.expert_bytes < none_t.expert_bytes, "the experts make way");
        assert_eq!(two.host.experts + t.experts, none_all);
        assert!(t.bytes() <= machine.cards[0].usable_bytes - machine.cards[0].margin_bytes);

        // The reading after the captures: every planned term made, and the graphs.
        let free = 24_000 << 20;
        let after = |planned: &CardTotals, extra: u64| {
            let made = planned.bytes() - CONTEXT_SELF + extra;
            CardMade::of(
                0,
                &machine.cards[0],
                planned,
                CardPhase::FirstPrompt,
                free,
                free - made,
            )
        };
        assert_eq!(
            after(t, 0).past(),
            None,
            "the plan counts the graphs it made"
        );
        assert_eq!(
            after(&none_t, want).past(),
            Some(want),
            "a plan without the term is past its count by the graphs"
        );

        // One slot of the draft: its verify pass alone, through the plan of one slot.
        let one = plan(&inputs, &machine, &levers, 1);
        assert_eq!(
            one.cards[0].graph_bytes,
            graph_bytes(nodes.pass).next_multiple_of(granule.get())
        );

        // One plain slot captures nothing: the plan of no captures, byte for byte.
        inputs.captures = None;
        let plain = plan(&inputs, &machine, &levers, 1);
        let (cards, n_l) = (format!("{:?}", plain.cards), plain.n_l);
        inputs.captures = Some(CaptureRule {
            undrafted: CaptureArm {
                draft: None,
                rows: 1,
                one_pass: true,
            },
            ..rule
        });
        assert_eq!(
            rule.of(1, false, 8192),
            LoadCaptures::of(1, LOOKUP.draft, false, (2, (8, 8)))
        );
        let plain_set = plan(&inputs, &machine, &levers, 1);
        assert_eq!(plain_set.cards[0].graph_bytes, 0);
        assert_eq!(cards, format!("{:?}", plain_set.cards));
        assert_eq!(n_l, plain_set.n_l);
    }

    /// A qwen4exp file whose PLE table is F8 rows and whose layer 2 routed
    /// stacks are NVFP4 with an expert scale each describes with every scale
    /// beside its tensor (the shared walk's rule, no row of the family's
    /// table): the table's on the PLE site, each stack's on its layer, each
    /// left in the file for the load to read by name. The file's table is
    /// read where it lies; a header's, and a checkpoint folder's whose part
    /// source makes it, from the NVMe tier at every room. FAIL-first: the
    /// located folder read its made table as the file's, on the host.
    #[test]
    fn an_f8_ple_table_and_its_scale_describe() {
        use crate::arch::qwen35moe::hparams::tests::{keys, tensors};
        use crate::arch::synthetic::{Ty, V, header_typed};
        use crate::placement::workstation::{self, HostRead};
        use crate::placement::{self, PlanLevers, Role};
        use gguf::Split;

        let table = "per_layer_token_embd.weight";
        let scale = "per_layer_token_embd.scale";
        let stack_scales = [
            "blk.2.ffn_gate_exps.scale",
            "blk.2.ffn_up_exps.scale",
            "blk.2.ffn_down_exps.scale",
        ];
        let typed: Vec<_> = tensors()
            .into_iter()
            .map(|(n, d)| {
                if n == table {
                    (n, d, Ty::F8Rows)
                } else if n.starts_with("blk.2.ffn_") && n.ends_with("_exps.weight") {
                    (n, vec![64, 1, 8], Ty::Nvfp4)
                } else if n.contains(".ffn_") && n.ends_with("_exps.weight") {
                    (n, vec![64, 1, 8], Ty::Q8_0)
                } else if n.ends_with(".attn_q.weight") {
                    // The query projection writes each of the 4 heads' 16
                    // values and its gate beside them.
                    (n, vec![64, 128], Ty::F32)
                } else if n == "output.weight" {
                    // A head a card head reads, whose passes' heads a plan of
                    // two slots counts.
                    (n, vec![64, 20], Ty::Q8_0)
                } else {
                    (n, d, Ty::F32)
                }
            })
            .chain([(scale.to_string(), vec![1], Ty::F32)])
            .chain(
                stack_scales
                    .iter()
                    .map(|n| (n.to_string(), vec![8], Ty::F32)),
            )
            .collect();
        let pre = [("tokenizer.ggml.pre", V::Str("qwen35"))];
        let path = header_typed("q4x-f8-ple", "qwen4exp", &keys(), &pre, &typed);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let inputs = super::PlanInputs::describe_in(&split, (u64::MAX, HostRead::Given))
            .expect("the file describes");
        let layout = gguf::write::Layout::new(
            split.keys(),
            split
                .iter_tensors()
                .map(|(_, t)| gguf::write::TensorDecl {
                    name: t.name.clone(),
                    dims: t.dims.clone(),
                    type_id: t.ty.as_u32(),
                    nbytes: t.nbytes,
                })
                .collect(),
        )
        .unwrap();
        let header = Split::header_only(path.clone(), &layout).unwrap();
        assert!(!split.is_header_only());
        assert!(header.is_header_only());
        let source = super::PlanInputs::describe_in(&header, (u64::MAX, HostRead::Given))
            .expect("the folder header describes");
        let made = (0..split.tensor_count())
            .map(|_| gguf::Place::Made)
            .collect();
        let located = Split::located(path.clone(), &layout, std::slice::from_ref(&path), made)
            .expect("a folder whose part source makes every tensor");
        assert!(!located.is_header_only());
        let located = super::PlanInputs::describe_in(&located, (u64::MAX, HostRead::Given))
            .expect("the located folder describes");
        assert_eq!(located.row_source, placement::RowTableSource::Parts);
        assert_eq!(inputs.row_source, placement::RowTableSource::Split);
        let machine = super::machine(
            super::A6000,
            crate::arch::qwen35moe::place::Stack::q8_blocks32(inputs.model.layers),
            8,
        );
        let levers = PlanLevers {
            card_budget_bytes: bloomery_levers::CardBudget::default(),
            ..PlanLevers::default()
        };
        for ubatch in [1, 8, 512, 4096] {
            for (input, tier) in [
                (&inputs, placement::Device::Host),
                (&source, placement::Device::Nvme),
            ] {
                for plan in [
                    input.plan_with(&machine, (4096, ubatch), &levers, super::Experts::Card),
                    input.plan_nodes(&machine, (4096, ubatch), &levers, &[8]),
                    input.plan_with_slots(
                        &machine,
                        (4096, ubatch),
                        &levers,
                        super::Experts::Card,
                        2,
                    ),
                ] {
                    let plan = plan.unwrap();
                    assert_eq!(plan.row_tier().unwrap(), Some(tier));
                    if tier == placement::Device::Nvme {
                        assert_eq!(plan.host.table_bytes, 0);
                        assert_eq!(
                            plan.host.row_reserve_bytes,
                            placement::row_room(
                                &input.model,
                                runtime::stores::reader_columns(ubatch),
                                os::page_bytes().unwrap(),
                                input.row_source,
                            )
                            .unwrap()
                        );
                    }
                }
            }
        }
        // A folder's reserved part reads stay among the plan's host reserves where the table's
        // tier sets its row room, so the need is the plan's.
        let mut folder = machine;
        workstation::reserve_part_reads(&mut folder, 17);
        for input in [&inputs, &source] {
            let plan = input
                .plan_with(&folder, (4096, 512), &levers, super::Experts::Card)
                .unwrap();
            let need = workstation::HostNeed::of(&plan, 0);
            assert_eq!(need.read_ahead, 17);
            let how = workstation::Hosting {
                lock: false,
                arena_pinned: false,
            };
            need.classes(&plan, how).expect("the folder plan's need");
        }
        let _ = std::fs::remove_file(&path);
        let role = |name: &str| {
            inputs
                .model
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| (t.role, t.layer))
        };
        assert_eq!(role(table), Some((Role::EngramTable, Some(1))));
        assert_eq!(role(scale), Some((Role::Unread, Some(1))));
        for s in stack_scales {
            assert_eq!(role(s), Some((Role::Unread, Some(2))), "{s}");
        }
    }

    /// A qwen4exp plan spreads its experts at the KV floor the levers name
    /// (`PlanLevers::kv_floor`, `BLOOMERY_KV_FLOOR`) and keeps every other
    /// term at the context: on this header's one attention layer the 1 GiB
    /// of K/V planes a 65,536-position cap takes holds 15 of the model's 32
    /// experts, and a 4,096-position floor gives all 32 back; the plan's
    /// `kv_floor` and cache term say so, and a floor above the context is
    /// refused by name. Unset, the plan is the one the lever unset made:
    /// its cache term is the cap's own KV.
    ///
    /// FAIL-first: a floor read at the cap holds the cap's experts and no
    /// more.
    #[test]
    fn a_qwen4exp_plan_spreads_its_experts_at_the_kv_floor() {
        use crate::arch::qwen35moe::hparams::tests::{keys, tensors};
        use crate::arch::synthetic::{Ty, V, header_typed};
        use crate::placement::PlanLevers;
        use crate::placement::workstation::HostRead;

        let typed: Vec<_> = tensors()
            .into_iter()
            .map(|(n, d)| {
                // The program's card leg reads a Q4_K gate and up and a Q8_0
                // down ([`PROGRAM`]); a stack of another type keeps its
                // experts on the host.
                if n.contains(".ffn_gate_exps") || n.contains(".ffn_up_exps") {
                    (n, vec![2_621_440, 1, 8], Ty::Q4K)
                } else if n.contains(".ffn_down_exps") {
                    (n, vec![2_097_152, 1, 8], Ty::Q8_0)
                } else if n.ends_with(".attn_q.weight") {
                    (n, vec![64, 8_192], Ty::F32)
                } else {
                    (n, d, Ty::F32)
                }
            })
            .collect();
        let pre = [("tokenizer.ggml.pre", V::Str("qwen35"))];
        // The attention layer's key width 2,048, so its K/V planes alone are
        // half a GiB at the 65,536-position cap and a thirty-second of that
        // at the 4,096-position floor.
        let keys: Vec<(&str, V)> = keys()
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    match k {
                        "attention.key_length" | "attention.value_length" => V::U32(2_048),
                        _ => v,
                    },
                )
            })
            .collect();
        let path = header_typed("q4x-kvfloor", "qwen4exp", &keys, &pre, &typed);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let inputs = super::PlanInputs::describe_in(&split, (u64::MAX, HostRead::Given))
            .expect("the file describes");
        let _ = std::fs::remove_file(&path);
        // A card of 1.75 GiB whose room the cap's 1 GiB of K/V planes and
        // the model's 32 experts (~5 MB each) contend for: the cap holds
        // some of them, the floor's KV gives the rest back.
        let small = crate::placement::workstation::CardSpec {
            name: "small",
            total_bytes: 7 << 28,
            driver_reserve_bytes: 0,
            device: None,
            free_bytes: None,
            held_by: None,
            integrated: false,
            margin_bytes: Some(64 << 20),
            granule_bytes: crate::placement::workstation::GRANULE,
        };
        let machine = super::machine(
            small,
            crate::arch::qwen35moe::place::Stack::q8_blocks32(inputs.model.layers),
            8,
        );
        let levers = |floor: Option<u64>| PlanLevers {
            kv_floor: floor,
            ..PlanLevers::default()
        };
        let cap_plan = inputs
            .plan_with(&machine, (65_536, 8), &levers(None), super::Experts::Card)
            .expect("the cap's plan");
        let cap = &cap_plan.cards[0];
        let floored = inputs
            .plan_with(
                &machine,
                (65_536, 8),
                &levers(Some(4_096)),
                super::Experts::Card,
            )
            .expect("the floor's plan");
        // PIN(2027-01-01): 15 (was 14): at 8 rows the walk and its card route hold 3,566,208 B less
        // (294,964 + 150,812 B a row, its sets in one room), which with the 3,072,108 B the card had
        // over make one more expert of 5,177,344 B.
        assert_eq!(
            cap.experts, 15,
            "the cap's KV displaces the experts it cannot hold"
        );
        assert_eq!(
            floored.cards[0].experts,
            inputs.model.experts * inputs.model.layers as u64,
            "the floor's KV gives every expert back"
        );
        assert_eq!(floored.kv_floor, Some(4_096));
        assert!(cap_plan.kv_floor.is_none());
        assert_eq!(floored.ctx_max, 65_536, "the cap stays the plan's context");
        // The cache term is the floor's own — what a plan made at 4,096
        // positions holds — and unset it is the cap's.
        let floor_ctx = inputs
            .plan_with(
                &machine,
                (4_096, 8),
                &PlanLevers::default(),
                super::Experts::Card,
            )
            .expect("a plan at the floor's context");
        assert_eq!(floored.cards[0].kv_bytes, floor_ctx.cards[0].kv_bytes);
        let over = inputs
            .plan_with(
                &machine,
                (4_096, 8),
                &levers(Some(4_097)),
                super::Experts::Card,
            )
            .expect_err("a floor above the context is refused");
        let text = over.to_string();
        assert!(
            text.contains("BLOOMERY_KV_FLOOR") && text.contains("4097") && text.contains("4096"),
            "{text}"
        );
    }

    /// The synthetic qwen4exp file the host-backing plans are made from, named `name`: one
    /// attention layer whose K/V rows are 2,048 wide per head, routed stacks of 8 experts at
    /// Q4_K (gate, up) and Q8_0 (down), described with the host room unbounded and a 2 MiB page
    /// for a host-capable room, and a machine of one 1.75 GiB card.
    fn kv_host_fixture(name: &str) -> (super::PlanInputs, crate::placement::Machine) {
        use crate::arch::qwen35moe::hparams::tests::{keys, tensors};
        use crate::arch::synthetic::{Ty, V, header_typed};
        use crate::placement::workstation::HostRead;

        let typed: Vec<_> = tensors()
            .into_iter()
            .map(|(n, d)| {
                if n.contains(".ffn_gate_exps") || n.contains(".ffn_up_exps") {
                    (n, vec![2_621_440, 1, 8], Ty::Q4K)
                } else if n.contains(".ffn_down_exps") {
                    (n, vec![2_097_152, 1, 8], Ty::Q8_0)
                } else if n.ends_with(".attn_q.weight") {
                    (n, vec![64, 8_192], Ty::F32)
                } else {
                    (n, d, Ty::F32)
                }
            })
            .collect();
        let pre = [("tokenizer.ggml.pre", V::Str("qwen35"))];
        let keys: Vec<(&str, V)> = keys()
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    match k {
                        "attention.key_length" | "attention.value_length" => V::U32(2_048),
                        _ => v,
                    },
                )
            })
            .collect();
        let path = header_typed(name, "qwen4exp", &keys, &pre, &typed);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let mut inputs = super::PlanInputs::describe_in(&split, (u64::MAX, HostRead::Given))
            .expect("the file describes");
        let _ = std::fs::remove_file(&path);
        inputs.kv_host_page = Some(2u64 << 20);
        let small = crate::placement::workstation::CardSpec {
            name: "small",
            total_bytes: 7 << 28,
            driver_reserve_bytes: 0,
            device: None,
            free_bytes: None,
            held_by: None,
            integrated: false,
            margin_bytes: Some(64 << 20),
            granule_bytes: crate::placement::workstation::GRANULE,
        };
        let machine = super::machine(
            small,
            crate::arch::qwen35moe::place::Stack::q8_blocks32(inputs.model.layers),
            8,
        );
        (inputs, machine)
    }

    /// A qwen4exp plan under `BLOOMERY_KV_HOST=all` holds its K/V planes on
    /// the host: the card's cache term drops the planes (the half GiB the
    /// cap takes on this header's one attention layer), so the expert spread
    /// gets their bytes as a floor's do — every expert back where the cap's
    /// KV displaced all but 15 — while the pooled keys, the ring and the
    /// stage rows stay counted. The host counts the planes' whole bytes,
    /// every plane buffer rounded at the page a host-capable room takes, out
    /// of the room the plan was made at, refused by name one byte under
    /// their need; the plan's `kv_host` says the backing, and `all` beside a
    /// `BLOOMERY_KV_FLOOR` is refused by name.
    ///
    /// FAIL-first: a plan that ignores the backing holds the cap's 15
    /// experts and its cap's cache term.
    #[test]
    fn a_qwen4exp_plan_holds_its_kv_planes_on_the_host_under_all() {
        use crate::placement::PlanLevers;
        use crate::placement::workstation::{HostNeed, HostRead};
        use bloomery_levers::KvHost;
        use runtime::stores::kv_plane_bytes;

        let (mut inputs, machine) = kv_host_fixture("q4x-kvhost");
        let page = 2u64 << 20;
        // The one attention layer's planes, derived from its header shape:
        // what leaves the card's cache term and lands on the host, each of
        // the two plane buffers rounded at the host-capable page.
        let g = inputs
            .spec
            .layers
            .iter()
            .find_map(|l| match &l.mixer {
                Mixer::Gqa(g) if g.select.is_some() => Some((g.kv_heads, g.head_dim)),
                _ => None,
            })
            .expect("a selecting layer");
        let (heads, dim) = (u64::from(g.0), u64::from(g.1));
        let planes = kv_plane_bytes(heads as usize, dim as usize, false, 65_536);
        let whole_bytes = |n: u64, at: u64| n.div_ceil(at) * at;
        let on_host = 2 * whole_bytes(heads * 65_536 * dim * 2, page);
        assert!(
            on_host >= planes && on_host - planes < 2 * page,
            "the host bytes are the planes' two buffers page-rounded: {on_host} over {planes}"
        );
        let off = inputs
            .plan_with(
                &machine,
                (65_536, 8),
                &PlanLevers::default(),
                super::Experts::Card,
            )
            .expect("the cap's plan");
        assert_eq!(off.kv_host, KvHost::Off);
        assert_eq!(
            off.cards[0].experts, 15,
            "the cap's KV displaces the experts"
        );
        let all = inputs
            .plan_with(
                &machine,
                (65_536, 8),
                &PlanLevers {
                    kv_host: KvHost::All,
                    ..PlanLevers::default()
                },
                super::Experts::Card,
            )
            .expect("the plan under all");
        assert_eq!(all.kv_host, KvHost::All);
        assert!(all.kv_floor.is_none(), "all needs no floor");
        assert_eq!(
            all.cards[0].experts,
            inputs.model.experts * inputs.model.layers as u64,
            "the planes' bytes give every expert back"
        );
        assert!(
            all.cards[0].experts > off.cards[0].experts,
            "the expert spread got the planes' bytes"
        );
        assert_eq!(
            all.cards[0].kv_bytes,
            off.cards[0].kv_bytes - planes,
            "the cache term drops exactly the planes, the pooled keys and ring kept"
        );
        assert_eq!(
            all.host.kv_host_bytes, on_host,
            "the host holds the planes' whole bytes, both plane buffers rounded at the page"
        );
        // The room the plan was made at takes the planes or refuses by name:
        // its need with them is the boundary, and the refusal is the planes'
        // own (it runs before the PLE table's tier and the NVMe tier's split
        // read the room).
        let need = HostNeed::of(&all, 0).plan_bytes();
        inputs.room = (need - 1, HostRead::Given);
        let over = inputs
            .plan_with(
                &machine,
                (65_536, 8),
                &PlanLevers {
                    kv_host: KvHost::All,
                    ..PlanLevers::default()
                },
                super::Experts::Card,
            )
            .expect_err("one byte under the need is refused");
        assert!(matches!(
            &over,
            PlaceError::Placement(PlacementError::KvHostOverHost { bytes, .. }) if *bytes == on_host
        ));
        let text = over.to_string();
        assert!(
            text.contains("BLOOMERY_KV_HOST") && text.contains("planes"),
            "{text}"
        );
        // `all` beside a floor is refused by name: it already plans the
        // spread at a zero card position.
        inputs.room = (u64::MAX, HostRead::Given);
        let both = inputs
            .plan_with(
                &machine,
                (65_536, 8),
                &PlanLevers {
                    kv_host: KvHost::All,
                    kv_floor: Some(4_096),
                    ..PlanLevers::default()
                },
                super::Experts::Card,
            )
            .expect_err("all beside a floor is refused");
        let text = both.to_string();
        assert!(
            text.contains("BLOOMERY_KV_HOST") && text.contains("BLOOMERY_KV_FLOOR"),
            "{text}"
        );
    }

    /// A qwen4exp plan under the default `spill` and a `BLOOMERY_KV_FLOOR` charges the host the
    /// pages of its K/V planes past the floor, and charges them as growth: the plane buffers
    /// are host-capable rooms, so the load yields host experts to them as they fill
    /// (`PlanInputs::kv_host_charge`, `KvBytes::host_yields` of the layout) [derived by hand
    /// from the header: one selecting layer, `heads` kv heads of 2,048 values, K and V planes of
    /// f16, 2 MiB pages]. A plane run is 65,536 x 2,048 x 2 B = 128 pages at the cap and 4,096 x
    /// 2,048 x 2 B = 8 pages at the floor, so the planes hold 2 x `heads` x 120 pages past it:
    /// the plan's `kv_host_bytes`, none of it charged at the floor (`floor_bytes` 0, no ring
    /// shadow on this family), all of it `grow_bytes`; a room that holds them beside every host
    /// expert pages nothing (`GrowHold::Room`). `off`, or no floor, charge nothing and arm
    /// nothing. Before this change a `spill` plan counted no page of them against the room at
    /// all. The experts the split pages and the growth they yield to are the owner's tests
    /// (`placement::tests::host_grow`); this file's table of rows (PLE) moves after the pages
    /// are counted, so its room does not page them.
    // PIN(2026-11-18): host K/V charged at the floor, grown by yield. Before, the plan counted
    // the host K/V of a Qwen3.8 file only under `all` (0 B under `spill`, so a session's growth
    // past the floor could meet no room); now `spill` counts the pages past the floor and the
    // paged experts yield to them.
    // Mutants: `kv_host_charge` returning `None` under `spill` (nothing grows),
    // `host_yields` false on the layout (the charge stays at the cap).
    #[test]
    fn a_qwen4exp_plan_under_spill_grows_its_host_pages_by_yield() {
        use crate::placement::workstation::{HostNeed, HostRead};
        use crate::placement::{GrowHold, PlanLevers};
        use bloomery_levers::KvHost;

        let (mut inputs, machine) = kv_host_fixture("q4x-kvhost-grow");
        let page = 2u64 << 20;
        let (heads, dim) = inputs
            .spec
            .layers
            .iter()
            .find_map(|l| match &l.mixer {
                Mixer::Gqa(g) if g.select.is_some() => Some((g.kv_heads, g.head_dim)),
                _ => None,
            })
            .map(|(h, d)| (u64::from(h), u64::from(d)))
            .expect("a selecting layer");
        let whole = |n: u64| n.div_ceil(page) * page;
        let planes_at = |at: u64| 2 * whole(heads * at * dim * 2);
        let past_floor = planes_at(65_536) - planes_at(4_096);
        assert_eq!(
            past_floor,
            2 * heads * 120 * page,
            "120 pages a run past the floor"
        );
        let levers = |host, floor| PlanLevers {
            kv_host: host,
            kv_floor: floor,
            ..PlanLevers::default()
        };
        fn plan<'a>(
            inputs: &'a super::PlanInputs,
            machine: &'a crate::placement::Machine,
            levers: &PlanLevers,
            experts: super::Experts,
        ) -> crate::placement::Plan<'a> {
            inputs
                .plan_with(machine, (65_536, 8), levers, experts)
                .expect("the plan")
        }
        let card = super::Experts::Card;
        let spill = plan(&inputs, &machine, &levers(KvHost::Spill, Some(4_096)), card);
        assert_eq!(spill.host.kv_host_bytes, past_floor);
        let grow = &spill.host.grow;
        assert_eq!(grow.hold, GrowHold::Room);
        assert_eq!(
            (grow.floor, grow.floor_bytes, grow.grow_bytes),
            (4_096, 0, past_floor)
        );
        assert!(grow.yields.is_empty(), "the room pages no expert");
        // The card's experts making room for the pages is the load's: it plans as `spill`, the host
        // room for the pages past the floor what an expert that made way for one takes there.
        let experts = plan(
            &inputs,
            &machine,
            &levers(KvHost::Experts, Some(4_096)),
            card,
        );
        assert_eq!(
            (experts.host.kv_host_bytes, &experts.n_l),
            (past_floor, &spill.n_l)
        );
        for (host, floor, why) in [
            (KvHost::Off, Some(4_096), "no host backing"),
            (KvHost::Spill, None, "no floor in force"),
        ] {
            let held = plan(&inputs, &machine, &levers(host, floor), card);
            assert_eq!(held.host.kv_host_bytes, 0, "{why}");
            assert!(!held.host.grow.armed(), "{why}");
        }
        // The pages count against the room the plan is made at: with every expert on the card
        // the room one byte under the need cannot hold them and the plan is refused by name,
        // where before a `spill` plan counted none.
        let need = HostNeed::of(&spill, 0).plan_bytes();
        inputs.room = (need - 1, HostRead::Given);
        let over = inputs
            .plan_with(
                &machine,
                (65_536, 8),
                &levers(KvHost::Spill, Some(4_096)),
                card,
            )
            .expect_err("one byte under the need is refused");
        assert!(matches!(
            &over,
            PlaceError::Placement(PlacementError::KvHostOverHost { bytes, .. }) if *bytes == past_floor
        ));
    }

    /// The hint of where the card stops holding a slot's K/V ([`super::PlanInputs::kv_spill_terms`])
    /// reads the plan's own terms: on a card with no free byte the card holds the floor alone in
    /// either cache format, and the host bytes at the slot's context are exactly the plan's own
    /// charge for the pages past the floor (`kv_host_bytes`, the same [`kv_host_room`] sum); fewer
    /// free bytes, or a room that holds for the pooled keys, never add positions; q8_0 holds at
    /// least what f16 holds. No hint where the user set the format, where the backing is `off` or
    /// `all`, or where no floor is in force. The layout the plan counts is f16 unless the cache
    /// format moved it: the default is the f16 the hint describes.
    ///
    /// FAIL-first: terms that read the q8_0 layout for f16 (`in_format(true)` for both) move the
    /// first hint's host bytes off the plan's charge.
    #[test]
    fn the_kv_hint_reads_the_plans_terms() {
        use crate::placement::{Machine, Plan, PlanLevers};
        use bloomery_levers::KvHost;

        fn plan<'a>(
            inputs: &'a super::PlanInputs,
            machine: &'a Machine,
            host: KvHost,
            floor: Option<u64>,
        ) -> Plan<'a> {
            let levers = PlanLevers {
                kv_host: host,
                kv_floor: floor,
                ..PlanLevers::default()
            };
            inputs
                .plan_with(machine, (65_536, 8), &levers, super::Experts::Card)
                .expect("the plan")
        }
        let (mut inputs, machine) = kv_host_fixture("q4x-kvhint");
        assert!(!inputs.kv.is_q8(), "the default cache is f16");
        let hint_of = |plan: &Plan<'_>, free: u64, set: bool, hold: bool| {
            inputs
                .kv_spill_terms(plan, (65_536, 1), set)
                .expect("the page was read")
                .and_then(|t| t.hint(free, hold))
        };
        let hint = |plan: &Plan<'_>, free: u64, set: bool| hint_of(plan, free, set, false);
        let spill = plan(&inputs, &machine, KvHost::Spill, Some(4_096));
        let none = hint(&spill, 0, false).expect("no free byte spills at the floor");
        assert_eq!(none.ctx, 65_536);
        assert_eq!(none.f16.positions, 4_096);
        assert_eq!(none.q8.positions, 4_096);
        assert_eq!(
            none.f16.host_bytes, spill.host.kv_host_bytes,
            "the host holds the plan's own pages past the floor"
        );
        let on = |free: u64| {
            hint(&spill, free, false)
                .map_or((65_536, 65_536), |h| (h.f16.positions, h.q8.positions))
        };
        let (plain, fewer) = (on(2 << 30), on(1 << 30));
        assert!(fewer.0 <= plain.0, "fewer free bytes never add positions");
        let held = hint_of(&spill, 2 << 30, false, true).map_or(65_536, |h| h.f16.positions);
        assert!(
            held <= plain.0,
            "holding for the pooled keys never adds positions"
        );
        assert!(plain.1 >= plain.0, "q8_0 holds what f16 holds");
        assert_eq!(hint(&spill, 0, true), None, "the user set the format");
        for (host, floor, why) in [
            (KvHost::Off, Some(4_096), "off"),
            (KvHost::All, None, "all"),
            (KvHost::Spill, None, "no floor in force"),
        ] {
            let held = plan(&inputs, &machine, host, floor);
            assert_eq!(hint(&held, 0, false), None, "{why}");
        }
        // `BLOOMERY_KV_HOST=off` leaves `kv_host_page` unread (`kv_default_at`): `kv_spill_terms`
        // has no spill hint to produce and must not refuse on the unread host page.
        inputs.kv_host_page = None;
        let off_plan = plan(&inputs, &machine, KvHost::Off, Some(4_096));
        assert!(
            inputs
                .kv_spill_terms(&off_plan, (65_536, 1), false)
                .expect("off needs no host page")
                .is_none()
        );
    }

    /// A qwen4exp plan whose K/V pages under `spill` pass the host room reads as a short host, so
    /// the default context steps down to the largest whose pages the room holds, and a set
    /// context over it is `DoesNotFit` naming the host and that largest share; a room under what
    /// the least context needs is the plan's own refusal, which no context lowers. The room is
    /// the least that holds the plan at 16,384 positions (found by bisection: the PLE table's
    /// bytes count before the pages, so it is no sum of the plan's terms), and each 1,024
    /// positions past it is two pages a kv head more [derived from the header: `heads` x 4 MiB a
    /// step], so 16,384 is the largest context that holds. FAIL-first: `PlanRefusal::short`
    /// with the card's reading alone leaves the first plan's refusal the seat's error for both
    /// asks.
    #[test]
    fn a_qwen4exp_kv_pages_past_the_host_room_ask_a_smaller_context() {
        use crate::placement::PlanLevers;
        use crate::placement::ctx_ask::{
            Ask, AskError, Limit, PlanRefusal, Rule, Short, Side, Steps, choose, probe_of,
        };
        use crate::placement::workstation::HostRead;
        use bloomery_levers::KvHost;

        const STEPS: Steps = Steps {
            floor: 4_096,
            step: 1_024,
        };
        const LIMIT: Limit = Limit {
            positions: 65_536,
            source: "trained",
        };
        let (mut inputs, machine) = kv_host_fixture("q4x-kvhost-short");
        let levers = PlanLevers {
            kv_host: KvHost::Spill,
            kv_floor: Some(4_096),
            ..PlanLevers::default()
        };
        let card = super::Experts::Card;
        let mut least_room = |ctx: u64| {
            let (mut under, mut holds) = (0u64, u64::MAX);
            while holds - under > 1 {
                let mid = under + (holds - under) / 2;
                inputs.room = (mid, HostRead::Given);
                if inputs.plan_with(&machine, (ctx, 8), &levers, card).is_ok() {
                    holds = mid;
                } else {
                    under = mid;
                }
            }
            holds
        };
        let held = 16_384;
        let (room, floor_room) = (least_room(held), least_room(STEPS.floor));
        assert!(floor_room < room, "the floor's room is under the pages'");
        inputs.room = (room, HostRead::Given);
        let plan_at =
            |c: u64| probe_of(inputs.plan_with(&machine, (c, 8), &levers, card).map(|_| c));

        let over = inputs
            .plan_with(&machine, (65_536, 8), &levers, card)
            .expect_err("the cap's pages pass the room");
        let PlaceError::Placement(PlacementError::KvHostOverHost {
            bytes, headroom, ..
        }) = &over
        else {
            panic!("the pages' own refusal: {over}");
        };
        assert_eq!(
            over.short(),
            Some(Short {
                on: Side::Host,
                need: *bytes,
                room: *headroom
            })
        );
        assert_eq!(over.card_short(), None);

        let chosen = choose(Ask::Default, 1, LIMIT, STEPS, plan_at)
            .expect("the default steps down to the pages the room holds");
        assert_eq!(chosen.slot_ctx, held);
        assert!(
            matches!(chosen.rule, Rule::Fitted { from: 65_536, short } if short.on == Side::Host),
            "fitted from the cap on the host"
        );
        let AskError::DoesNotFit { short, largest, .. } =
            choose(Ask::Set { total: 65_536 }, 1, LIMIT, STEPS, plan_at)
                .err()
                .expect("the set context is over the room")
        else {
            panic!("a set context over the host room is DoesNotFit");
        };
        assert_eq!((short.on, largest), (Side::Host, Some(held)));

        // A room under the floor's own need is no context's: the default's floor is short on the
        // host, reported as a short with its need and room. PIN(2026-12-05): this was the plan's
        // own refusal (`host_floor_short`, never retried). The NVMe tier's floor holds K/V pages
        // and sequence states, so a smaller context lowers it: an unset context steps down to the
        // largest the room holds instead of refusing at the target (q4fit: a 12 GB card + 20 GB
        // room start was refused at 1,048,576 positions). FAIL-first: a `short` that leaves out
        // `host_room_short` ends the search at the target as `AskError::Plan`, red on the
        // `FloorShort` match below.
        inputs.room = (floor_room - 1, HostRead::Given);
        let plan_at =
            |c: u64| probe_of(inputs.plan_with(&machine, (c, 8), &levers, card).map(|_| c));
        let refused = choose(Ask::Default, 1, LIMIT, STEPS, plan_at)
            .err()
            .expect("no context holds");
        assert!(
            matches!(
                &refused,
                AskError::FloorShort { floor, slots: 1, short }
                    if *floor == STEPS.floor && short.on == Side::Host && short.need > short.room
            ),
            "the floor is short on the host: {refused}"
        );
    }

    /// A qwen4exp file's stream slot is its widest routed expert, the gate, up and down at their
    /// file bytes: three Q8_0 rows of 64 values, 68 B each, or three NVFP4 rows, 36 B each, and
    /// each NVFP4 stack's four-byte tensor scale. A load of every expert on the host streams
    /// nothing (slot 0), keeping the need of the plan without staging. The lane's staging a plan
    /// reserves for the slot (`workstation::reserve_stream_staging`) is the need's, pinned: 64
    /// slots more than the plan without it, an NVFP4 slot's scales included. FAIL-first: the
    /// qwen38 seat and the CLI planned the Qwen3.8 stream's staging nowhere, then reserved it for
    /// a load of every expert on the host, which streams nothing.
    #[test]
    fn a_stream_slot_is_the_widest_routed_expert() {
        use crate::arch::qwen35moe::hparams::tests::{keys, tensors};
        use crate::arch::synthetic::{Ty, V, header_typed};
        use crate::placement::PlanLevers;
        use crate::placement::workstation::{self, HostNeed, HostRead, Hosting};

        let described = |name: &str, nvfp4: bool| {
            let typed: Vec<_> = tensors()
                .into_iter()
                .map(|(n, d)| {
                    if n.contains(".ffn_") && n.ends_with("_exps.weight") {
                        let ty = if nvfp4 { Ty::Nvfp4 } else { Ty::Q8_0 };
                        (n, vec![64, 1, 8], ty)
                    } else if n.ends_with(".attn_q.weight") {
                        (n, vec![64, 128], Ty::F32)
                    } else {
                        (n, d, Ty::F32)
                    }
                })
                .collect();
            let pre = [("tokenizer.ggml.pre", V::Str("qwen35"))];
            let path = header_typed(name, "qwen4exp", &keys(), &pre, &typed);
            let split = gguf::Split::open(&path).expect("the synthetic header opens");
            let inputs = super::PlanInputs::describe_in(&split, (u64::MAX, HostRead::Given))
                .expect("the file describes");
            let _ = std::fs::remove_file(&path);
            inputs
        };
        let (card, host) = (super::Experts::Card, super::Experts::Host);
        let words = described("q4x-stream-slot", false);
        assert_eq!(words.stream_slot(card).unwrap(), 3 * 68);
        // PIN(2026-11-02): NVFP4 planes stream as the file's blocks do (every ring pass reads the
        // half in the card stacks' forms), and a slot stages each stack's four-byte f32 tensor
        // scale beside its planes; a planes file's slot was 0, then 3 * 36 without the scales.
        let planes = described("q4x-stream-planes", true);
        assert_eq!(planes.stream_slot(card).unwrap(), 3 * 40);
        assert_eq!(planes.stream_slot(host).unwrap(), 0);
        let machine = super::machine(
            super::A6000,
            crate::arch::qwen35moe::place::Stack::q8_blocks32(words.model.layers),
            8,
        );
        let mut staged = machine.clone();
        workstation::reserve_stream_staging(&mut staged, words.stream_slot(card).unwrap());
        let mut host_only = machine.clone();
        workstation::reserve_stream_staging(&mut host_only, words.stream_slot(host).unwrap());
        let levers = PlanLevers {
            card_budget_bytes: bloomery_levers::CardBudget::default(),
            ..PlanLevers::default()
        };
        let how = Hosting {
            lock: false,
            arena_pinned: false,
        };
        let pinned = |inputs: &super::PlanInputs, m, experts| {
            let plan = inputs.plan_with(m, (4096, 512), &levers, experts).unwrap();
            let need = HostNeed::of(&plan, 0);
            need.classes(&plan, how).expect("the plan's need").pinned
        };
        assert_eq!(
            pinned(&words, &staged, card),
            pinned(&words, &machine, card) + 64 * 3 * 68
        );
        assert_eq!(
            pinned(&words, &host_only, host),
            pinned(&words, &machine, host)
        );
        let mut staged_planes = machine.clone();
        workstation::reserve_stream_staging(&mut staged_planes, planes.stream_slot(card).unwrap());
        assert_eq!(
            pinned(&planes, &staged_planes, card),
            pinned(&planes, &machine, card) + 64 * 3 * 40
        );
    }

    /// One saved sequence state of Qwen3.8's 48 layers (36 GDN, every fourth
    /// one attention, the PLE ring on layer 1) at a context of whole pools
    /// [derived]: twelve attention layers' 2,048 B a position and 256 B a
    /// pool of four, and checkpoint copies of 36 · 4,126,736 B (the committed
    /// lane, conv ring and carry, not the record a layer holds), the
    /// PLE ring's 696,320 B and twelve raw key rings of 2,816 B.
    #[test]
    fn qwen38_state_bytes() {
        let kv = KvLayout {
            kinds: (0..48)
                .map(|l| {
                    if l % 4 == 3 {
                        Kind::Attention
                    } else {
                        Kind::DeltaRule
                    }
                })
                .collect(),
            replay: runtime::stores::DELTA_REPLAY_BYTES,
            recurrent: recurrent_bytes(48, 16, 128, 4)
                + delta_lane_bytes(48, 128, 1)
                + delta_record_bytes(48, 128, DELTA_VERIFY_ROWS)
                + delta_carry_bytes(48, 16, 128),
            copy: recurrent_bytes(48, 16, 128, 4) + delta_carry_bytes(48, 16, 128),
            ple: Some((1, ple_ring_bytes(4, 3, 4, 2560))),
            kv_heads: 2,
            head_dim: 256,
            select: Some((
                128,
                (0..48).map(|l| if l % 4 == 3 { 4 } else { 0 }).collect(),
            )),
            top_k: 0,
            kv: KvPair::F16,
            rooms: None,
            rope_row: 64 * 4,
        };
        let checkpoint = 36 * 4_126_736 + 696_320 + 12 * 2816;
        assert_eq!(kv.state_bytes(0), checkpoint);
        assert_eq!(
            kv.state_bytes(262_144),
            12 * (262_144 * 2048 + 65_536 * 256) + 9 * checkpoint
        );
        assert_eq!(kv.state_bytes(262_144), 7_987_411_008);
        assert_eq!(
            kv.state_bytes(4097),
            12 * (4097 * 2048 + 1025 * 256) + 4 * checkpoint
        );
        let rows = 12 * (16_384 * 2048 + 4096 * 256);
        // PIN(2026-10-30): the Qwen3.5 spacing clause is removed; its files have no PLE table.
        assert_eq!(kv.state_bytes(16_384), rows + 5 * checkpoint);
    }

    /// The record term ([`gdn_bytes`], the layout's one rule): a Qwen3.6 GDN
    /// layer (32 value heads of 128, 16 key heads, a 4-tap conv) copies its
    /// lane, ring and carry, 2,457,600 + 397,328 B, and holds a stamp of 4 B
    /// beside them; a load that verifies adds a record of 8 rows of
    /// 32 · 3 · 128 f32, 393,216 B, so its 30 GDN layers hold 11,796,480 B
    /// more than a plain load's [derived]. A checkpoint copies the same
    /// bytes whatever the record. The layer's bytes follow the term.
    #[test]
    fn the_record_rows_are_the_layouts_input() {
        let plain = gdn_bytes(32, 16, 128, 4, 0);
        let verify = gdn_bytes(32, 16, 128, 4, PASS_ROWS);
        let copy = recurrent_bytes(32, 16, 128, 4) + delta_carry_bytes(32, 16, 128);
        assert_eq!(plain, (copy + 4, copy));
        assert_eq!(copy, 2_097_152 + 360_448 + 397_328);
        assert_eq!(verify.1, plain.1, "a checkpoint copies no record");
        assert_eq!(verify.0 - plain.0, 393_216);
        assert_eq!(30 * (verify.0 - plain.0), 11_796_480);
        let kinds = vec![Kind::DeltaRule, Kind::Attention];
        let layout = |rows| KvLayout {
            kinds: kinds.clone(),
            replay: if rows > 0 {
                runtime::stores::DELTA_REPLAY_BYTES
            } else {
                0
            },
            recurrent: gdn_bytes(32, 16, 128, 4, rows).0,
            copy: gdn_bytes(32, 16, 128, 4, rows).1,
            ple: None,
            kv_heads: 2,
            head_dim: 256,
            select: None,
            top_k: 0,
            kv: KvPair::F16,
            rooms: None,
            rope_row: 64 * 4,
        };
        assert_eq!(layout(0).layer_bytes(0, 4096), plain.0);
        assert_eq!(layout(PASS_ROWS).layer_bytes(0, 4096), verify.0);
        assert_eq!(
            layout(PASS_ROWS).layer_bytes(1, 4096),
            layout(0).layer_bytes(1, 4096)
        );
    }

    /// The cache lever's q8_0 term ([`KvLayout::in_q8`]): an attention
    /// layer's K/V at `17/16` bytes a value, plain or selecting, a selecting
    /// layer's index keys untouched (f16 in either layout).
    #[test]
    fn q8_layer_bytes() {
        let plain = KvLayout {
            kinds: vec![Kind::Attention],
            recurrent: 0,
            replay: 0,
            copy: 0,
            ple: None,
            kv_heads: 4,
            head_dim: 128,
            select: None,
            top_k: 0,
            kv: KvPair::F16,
            rooms: None,
            rope_row: 128 * 4,
        };
        let f16 = plain.layer_bytes(0, 4096);
        let q8 = plain.in_q8().layer_bytes(0, 4096);
        assert_eq!(f16, 4096 * 4 * 128 * 2 * 2);
        assert_eq!(q8, 4096 * 4 * 128 * 2 * 17 / 16);
        assert_eq!(q8 * 32, f16 * 17);
        let selecting = KvLayout {
            kinds: vec![Kind::Attention],
            recurrent: 0,
            replay: 0,
            copy: 0,
            ple: None,
            kv_heads: 2,
            head_dim: 256,
            select: Some((128, vec![4])),
            top_k: 0,
            kv: KvPair::F16,
            rooms: None,
            rope_row: 64 * 4,
        };
        let sel = selecting.layer_bytes(0, 4096);
        let idx = 1024 * 128 * 2 + 11 * 128 * 2;
        assert_eq!(sel, 4096 * 2 * 256 * 2 * 2 + idx);
        assert_eq!(
            selecting.in_q8().layer_bytes(0, 4096),
            4096 * 2 * 256 * 2 * 17 / 16 + idx
        );
    }

    #[test]
    fn the_stage_rope_row_is_rope_dims_not_the_head() {
        let layout = |rope_dims| {
            KvLayout::of_spec(&plain(Arch::Qwen35Moe, vec![gqa(1, rope_dims)]))
                .expect("a GQA layer is sized")
        };
        let narrow = layout(64);
        assert_eq!(narrow.stage_position_bytes(8), 64 * 4 * 8);
        assert_eq!(narrow.in_q8().stage_position_bytes(8), 64 * 4 * 8);
        assert_eq!(layout(128).stage_position_bytes(8), 128 * 4 * 8);
    }

    /// A trunk of GQA layers alone (a dense file's) holds a plane of every position a layer and
    /// nothing past its layers: K and V of 2 heads of 256 values in f16 [derived: `4096 · 2 · 2 ·
    /// 2 · 256` B].
    #[test]
    fn an_attention_trunk_holds_planes_alone() {
        let kv = KvLayout::of_spec(&plain(Arch::Llama, vec![gqa(2, 64), gqa(2, 64)]))
            .expect("a GQA layer is sized");
        assert_eq!(kv.layer_bytes(0, 4096), 4096 * 2 * 2 * 2 * 256);
        assert_eq!(kv.layer_bytes(1, 4097), 4097 * 2 * 2 * 2 * 256);
        assert_eq!(kv.layer_bytes(2, 4096), 0);
    }

    /// The cache of a trunk of one GDN layer and one GQA layer is the sum of its layers' bytes, the
    /// attention planes in q8_0's layout when the cache runs in it and the GDN layer's state the
    /// same in both [derived: the layer's state and conv ring, carry and lane stamp; the attention
    /// layer's `4096 · 2 · 2 · 256` values, 2 B each in f16, 17/16 B each in q8_0].
    #[test]
    fn a_hybrid_trunk_prices_its_attention_planes_in_the_cache_format() {
        let spec = plain(Arch::Qwen35, vec![gdn(), gqa(2, 64)]);
        let ctx = 4096;
        // PIN(2026-11-02): the shared delta store holds its carry and one lane stamp on plain loads too.
        let state = recurrent_bytes(4, 2, 128, 4)
            + delta_carry_bytes(4, 2, 128)
            + delta_lane_bytes(4, 128, 1);
        let f16 = KvLayout::trunk_bytes(&spec, ctx, false).expect("a hybrid trunk is sized");
        let q8 = KvLayout::trunk_bytes(&spec, ctx, true).expect("a hybrid trunk is sized");
        assert_eq!(f16, state + ctx * 2 * 2 * 256 * 2);
        assert_eq!(q8, state + ctx * 2 * 2 * 256 * 17 / 16);
        let layout = KvLayout::of_spec(&spec).expect("a hybrid trunk is sized");
        let sum = |kv: &KvLayout| (0..2).map(|l| kv.layer_bytes(l, ctx)).sum::<u64>();
        assert_eq!(f16, sum(&layout));
        assert_eq!(q8, sum(&layout.in_q8()));
    }

    /// A layer whose stores the layout does not size, and a layer of another shape than the first of
    /// its kind, are refused by their index.
    #[test]
    fn the_layout_refuses_a_layer_it_does_not_size() {
        let refused = |mixers| match KvLayout::of_spec(&plain(Arch::Qwen35Moe, mixers)) {
            Err(PlacementError::Unimplemented(list)) => list,
            other => panic!("want the layout's refusal, got {other:?}"),
        };
        let none = refused(vec![gqa(2, 64), Mixer::None]);
        assert_eq!(none.iter().map(|u| u.layer).collect::<Vec<_>>(), [Some(1)]);
        let wider = refused(vec![gqa(2, 64), gqa(2, 64), gqa(4, 64)]);
        assert_eq!(wider.iter().map(|u| u.layer).collect::<Vec<_>>(), [Some(2)]);
    }

    /// The plan is for the Qwen3.5 and Qwen3.8 bodies' files; another program's description is
    /// refused naming its architecture and program.
    #[test]
    fn a_description_of_another_program_is_refused_by_name() {
        for arch in [Arch::Qwen35Moe, Arch::Qwen35, Arch::Qwen4Exp, Arch::Llama] {
            let spec = plain(arch, vec![gqa(2, 64)]);
            assert!(refuse_other_program(&spec).is_ok(), "{arch:?}");
        }
        let err = refuse_other_program(&plain(Arch::Qwen3Moe, vec![gqa(2, 64)]))
            .expect_err("the qwen3moe body's file is not this plan's");
        let text = err.to_string();
        assert!(text.contains("is qwen3moe, run by qwen3moe"), "{text}");
        assert!(text.contains("the programs qwen35moe and qwen38"), "{text}");
    }

    /// The card rule over Qwen3.8's routed stacks ([`super::routed_rule`]) on
    /// six synthetic layers of the file's per-expert shapes (512 experts; a
    /// Q4_K gate and up of 640 rows of 2560 values, a Q5_1 down of 2560 rows
    /// of 640): layers 0, 1, 3 and 5 as most of the file's layers, layer 2 as
    /// its layer 2 (a q5_K gate and up, a q8_0 down), layer 4 as its layers 4,
    /// 30, 46 and 47 (a q8_0 down); each layer a 2560-value F32 norm first.
    mod card {
        use std::num::NonZeroU64;

        use gguf::GgmlType;

        use super::super::{PROGRAM, card_routed, routed_rule};
        use crate::placement::{
            self, Card, CardFormat, Device, Format, Host, KvBytes, Machine, ModelTensor,
            ModelTensors, Node, Plan, PlanLevers, Role,
        };

        const MIB: u64 = 1 << 20;
        const EXPERTS: u64 = 512;
        /// A Q4_K gate (or up) expert, 640 rows of ten 144-byte super-blocks.
        const GATE: u64 = 640 * 10 * 144;
        /// A Q5_1 down expert, 2560 rows of twenty 24-byte blocks.
        const DOWN: u64 = 2560 * 20 * 24;
        /// A Q5_K gate (or up) expert, 640 rows of ten 176-byte super-blocks.
        const GATE_Q5K: u64 = 640 * 10 * 176;
        /// A Q8_0 down expert, 2560 rows of twenty 34-byte blocks.
        const DOWN_Q80: u64 = 2560 * 20 * 34;
        /// An IQ4_NL down expert, 2560 rows of twenty 18-byte blocks.
        const DOWN_NL: u64 = 2560 * 20 * 18;

        /// Layer `l`'s card bytes an expert: its gate, up and down.
        fn expert_bytes(l: usize) -> u64 {
            match l {
                2 => 2 * GATE_Q5K + DOWN_Q80,
                4 => 2 * GATE + DOWN_Q80,
                _ => 2 * GATE + DOWN,
            }
        }

        struct NoKv;

        impl KvBytes for NoKv {
            fn layer_bytes(&self, _: usize, _: u64) -> u64 {
                0
            }
        }

        fn tensor(layer: usize, name: &str, role: Role, ty: GgmlType, dims: &[u64]) -> ModelTensor {
            let values: u64 = dims.iter().product();
            let (blck, size) = (
                ty.blck_size().expect("a block"),
                ty.type_size().expect("a size"),
            );
            ModelTensor {
                name: format!("blk.{layer}.{name}"),
                shard: 0,
                layer: Some(layer),
                role,
                ty,
                dims: dims.to_vec(),
                file_bytes: values / blck * size,
                gathered_rows: None,
            }
        }

        fn model() -> ModelTensors {
            let mut tensors = Vec::new();
            for l in 0..6 {
                let (gu, down) = match l {
                    2 => (GgmlType::Q5_K, GgmlType::Q8_0),
                    4 => (GgmlType::Q4_K, GgmlType::Q8_0),
                    _ => (GgmlType::Q4_K, GgmlType::Q5_1),
                };
                tensors.push(tensor(
                    l,
                    "ffn_norm.weight",
                    Role::Attention,
                    GgmlType::F32,
                    &[2560],
                ));
                for stem in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
                    tensors.push(tensor(
                        l,
                        stem,
                        Role::RoutedExperts,
                        gu,
                        &[2560, 640, EXPERTS],
                    ));
                }
                tensors.push(tensor(
                    l,
                    "ffn_down_exps.weight",
                    Role::RoutedExperts,
                    down,
                    &[640, 2560, EXPERTS],
                ));
            }
            ModelTensors {
                tensors,
                layers: 6,
                experts: EXPERTS,
                experts_used: 10,
                bf16_words: |_| false,
                dense_slab: None,
            }
        }

        fn machine(usable: u64) -> Machine {
            Machine {
                cards: vec![Card {
                    name: "card".to_string(),
                    tier_leg: None,
                    device: None,
                    usable_bytes: usable,
                    context_bytes: 0,
                    scratch_bytes: 0,
                    margin_bytes: 0,
                    granule_bytes: NonZeroU64::new(2 * MIB).expect("2 MiB"),
                    free_bytes: None,
                    held_by: None,
                    layers: 0..6,
                    head: true,
                    token_embedding: false,
                    reserve_only: false,
                    reserves: Vec::new(),
                }],
                tiers: Vec::new(),
                nodes: vec![Node {
                    host: Host {
                        usable_bytes: u64::MAX,
                        reserves: Vec::new(),
                    },
                    unified: None,
                }],
            }
        }

        fn card_plan<'a>(
            model: &'a ModelTensors,
            machine: &'a Machine,
            levers: &PlanLevers,
            reserve: u64,
        ) -> Plan<'a> {
            placement::plan_routed_reserving(
                model,
                machine,
                4096,
                &NoKv,
                levers,
                routed_rule(PROGRAM),
                reserve,
            )
            .expect("the card plan")
        }

        /// The card format of each routed type; the Q5_1, Q8_0 and IQ4_NL downs'
        /// card bytes are their file bytes, a whole Q5_1 tensor keeps its packed
        /// format and a whole Q8_0 tensor its planes.
        #[test]
        fn routed_types_and_formats() {
            for ty in [
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::Q5_1,
                GgmlType::Q3_K,
                GgmlType::Q6_K,
                GgmlType::Q8_0,
                GgmlType::IQ2_XS,
                GgmlType::IQ2_S,
                GgmlType::IQ3_XXS,
                GgmlType::IQ1_S,
                GgmlType::IQ4_XS,
                GgmlType::IQ1_M,
                GgmlType::Q1_0,
                GgmlType::IQ4_NL,
            ] {
                assert_eq!(card_routed(ty), Some(CardFormat::KQuant), "{ty}");
            }
            // PIN(2026-12-04): q6_K joined the card list for Qwen4-35B-A3B UD-Q4_K_XL
            // routed experts; q5_0 and tq2_0 have no card routed kernels.
            // PIN(2026-12-24): q3_K joined it by its down (`q3k_down_sel`).
            for ty in [GgmlType::Q5_0, GgmlType::TQ2_0] {
                assert_eq!(card_routed(ty), None, "{ty}");
            }
            for n in [1, 3, 323] {
                assert_eq!(
                    CardFormat::KQuant.resident_bytes(GgmlType::Q5_1, 640, 2560 * n),
                    Some(DOWN * n),
                    "{n} experts"
                );
                assert_eq!(
                    CardFormat::KQuant.resident_bytes(GgmlType::Q8_0, 640, 2560 * n),
                    Some(DOWN_Q80 * n),
                    "{n} experts"
                );
                assert_eq!(
                    CardFormat::KQuant.resident_bytes(GgmlType::IQ4_NL, 640, 2560 * n),
                    Some(DOWN_NL * n),
                    "{n} experts"
                );
            }
            // Rows of an odd count of blocks: the stream in whole words, a
            // whole number a row (35 blocks of 34 bytes over 3 rows: 3,570 B,
            // 893 words, 298 a row).
            assert_eq!(
                CardFormat::KQuant.buffer_bytes(GgmlType::Q8_0, 1120, 3),
                Some(vec![298 * 3 * 4])
            );
            assert_eq!(
                CardFormat::KQuant.resident_bytes(GgmlType::Q8_0, 48, 3),
                None
            );
            assert_eq!(CardFormat::of(GgmlType::Q5_1), Some(CardFormat::Q5_1));
            assert_eq!(CardFormat::of(GgmlType::Q8_0), Some(CardFormat::Q8_0Planes));
        }

        // PIN(2026-10-01): the card rule's counts on the synthetic model, every layer eligible
        // once the card reads a q5_K gate and up and a q8_0 down [derived: at six experts a layer
        // a q4_K gate and an up of 5,529,600 B take three 2 MiB granules each and a q5_1 down of
        // 7,372,800 B four, 20 MiB a layer; layer 2's q5_K gate and up of 6,758,400 B four each and
        // its q8_0 down of 10,444,800 B five, 26 MiB; layer 4's 6 + 6 + 10, 22 MiB; the six norms
        // share one granule: 130 MiB, and a seventh expert on layer 0 takes 6 MiB more, past 131
        // MiB. Under a reserve of 3 MiB the budget is 128 MiB: at five experts layer 5 takes 18
        // MiB, 128 MiB in all, and its sixth passes it. A replica of the rule reproduced the
        // four-layer counts these replaced (10 on layers 0, 1, 3, 5; 9 on layer 5 under the
        // reserve) before it gave these].
        const N_L: [u64; 6] = [6, 6, 6, 6, 6, 6];
        const N_L_RESERVED: [u64; 6] = [6, 6, 6, 6, 6, 5];
        const HEAP: u64 = 130 * MIB;
        const HEAP_RESERVED: u64 = 128 * MIB;

        /// The id prefix on every layer, the card experts reading each of its
        /// stacks; each card segment in the file's bytes as words,
        /// its bytes the prefix's file bytes; the rest on the host; deepseek2's
        /// `routed_row` still takes the packed q5_1.
        #[test]
        fn card_plan_holds_the_prefix_of_eligible_layers() {
            let (model, machine) = (model(), machine(131 * MIB));
            let plan = card_plan(&model, &machine, &PlanLevers::default(), 0);
            assert_eq!(plan.n_l, N_L);
            assert!(plan.violations().is_empty(), "{:?}", plan.violations());
            for r in &plan.rows {
                let t = &model.tensors[r.tensor];
                if t.role != Role::RoutedExperts {
                    continue;
                }
                let n = N_L[t.layer.expect("a layer")];
                let per = t.file_bytes / EXPERTS;
                let host = r.segments.last().expect("a host segment");
                assert_eq!(host.device, Device::Host, "{}", t.name);
                assert_eq!(host.resident_bytes, (EXPERTS - n) * per, "{}", t.name);
                match r.segments.as_slice() {
                    [_] => assert_eq!(n, 0, "{}", t.name),
                    [c, _] => {
                        assert_eq!(c.device, Device::Card(0), "{}", t.name);
                        assert_eq!(c.format, Format::Card(CardFormat::KQuant), "{}", t.name);
                        assert_eq!(c.resident_bytes, n * per, "{}", t.name);
                        let ids = c.experts.as_ref().map(|e| e.as_prefix());
                        assert_eq!(ids, Some(Some(n)), "{}", t.name);
                    }
                    s => panic!("{}: {} segments", t.name, s.len()),
                }
            }
            let c = &plan.cards[0];
            let expert_bytes: u64 = (0..6).map(|l| N_L[l] * expert_bytes(l)).sum();
            assert_eq!(c.expert_bytes, expert_bytes);
            assert_eq!(c.dense_bytes, 6 * 2560 * 4);
            assert_eq!(c.dense_bytes + c.expert_bytes + c.rounding_bytes, HEAP);
            let down = model
                .tensors
                .iter()
                .position(|t| t.name == "blk.0.ffn_down_exps.weight")
                .expect("layer 0's down");
            let prefix = placement::ExpertList::prefix(10).expect("a prefix");
            let row = placement::routed_row(down, &model.tensors[down], 0, prefix, &model)
                .expect("routed_row");
            assert_eq!(row.segments[0].format, Format::Card(CardFormat::Q5_1));
        }

        /// A reserve narrows the rule's budget and nothing else: the plan's
        /// card budget stays unset and its headroom is the card's usable bytes
        /// less its own heap.
        #[test]
        fn a_reserve_narrows_the_rule_alone() {
            let (model, machine) = (model(), machine(131 * MIB));
            let plan = card_plan(&model, &machine, &PlanLevers::default(), 3 * MIB);
            assert_eq!(plan.n_l, N_L_RESERVED);
            assert!(!plan.card_budget.is_set());
            let c = &plan.cards[0];
            assert_eq!(
                c.dense_bytes + c.expert_bytes + c.rounding_bytes,
                HEAP_RESERVED
            );
            assert_eq!(c.headroom_bytes, i128::from(131 * MIB - HEAP_RESERVED));
            assert!(plan.violations().is_empty(), "{:?}", plan.violations());
        }

        /// A card plan whose budget leaves no expert on the card is the
        /// host-routed plan of the same levers, field for field.
        #[test]
        fn a_card_plan_of_no_expert_is_the_host_plan() {
            let (model, machine) = (model(), machine(131 * MIB));
            let levers = PlanLevers {
                card_budget_bytes: Some(2 * MIB).into(),
                ..PlanLevers::default()
            };
            let card = card_plan(&model, &machine, &levers, 0);
            let host = placement::plan_host_routed(&model, &machine, 4096, &NoKv, &levers)
                .expect("the host plan");
            let view = |p: &Plan<'_>| {
                format!(
                    "{:?}",
                    (
                        &p.rows,
                        &p.cards,
                        &p.host,
                        p.nvme_bytes,
                        &p.n_l,
                        p.ctx_max,
                        &p.card_budget
                    )
                )
            };
            assert_eq!(card.n_l, [0; 6]);
            assert_eq!(view(&card), view(&host));
        }
    }

    mod mtp {
        use gguf::GgmlType;
        use models::headpick::{HeadSet, vocab_sha256};
        use models::{
            Act, Borrows, Ffn, Gqa, HcKind, HcSpec, LayerSpec, Mixer, Moe, MtpDraft, MtpHeadNorm,
            MtpInput, MtpSource, OutGate, Residual, Rope, RopeMode, Router, Score, Shared,
        };

        use super::super::{
            FileTensor, MtpInputs, MtpLoad, StoreRows, mtp_arena_bytes, mtp_split_pad, mtp_tensors,
            mtp_widened,
        };
        use crate::arch::synthetic::header;
        use crate::placement::{self, CardFormat, Device, PlanLevers, Role, RoutedRule};
        use gguf::digest::hex;

        /// The draft program's arena formula, at the file's vocabulary:
        /// the derived value the doc states, the dense flash partials' term
        /// the fixed 80 segments of a row's head.
        // PIN(2026-10-04): re-pinned for the ctx-free formula — the decode
        // flash's segment count is `flash_gqa::SEGMENTS` (80) at every cache
        // height [derived: the old pins' 47,186,092 B at ctx 3,072 counted
        // ceil(3,072/64) = 48 segments; the formula now holds 80, so the
        // arena at the file's 248,320-row head is 4 · (1,212,160 + 8·248,320
        // + 49,536·80 + 793 + 6,219,282) = 53,526,700 B, and only the
        // vocabulary moves it — one row of the head's logits, 4 · 8 B].
        // PIN(2026-10-24): the store walk holds no query rows or turned
        // queries, 4,718,592 B fewer [derived: 64 rows · (12,288 + 6,144) f32
        // · 4 B; 53,526,700 - 4,718,592 = 48,808,108 B].
        // PIN(2026-10-24): the HC bottleneck's BF16 pairs and refusal add 64 · 644 = 41,216 B.
        #[test]
        fn the_mtp_arena_formula() {
            assert_eq!(mtp_arena_bytes(248_320, 64), 48_849_324);
            assert_eq!(
                mtp_arena_bytes(248_320, 64),
                4 * (1_212_160 + 8 * 248_320 + 49_536 * 80 + 793 + 5_049_938)
            );
            assert_eq!(
                mtp_arena_bytes(248_321, 64) - mtp_arena_bytes(248_320, 64),
                4 * 8
            );
            // The wider store walk [derived: 78,895 · 512 = 40,394,240 values and the
            // two route tables of 2,048 and 512 slots, 4,164 and 1,044 words, 40,399,448 where 64
            // rows hold 5,049,938; the input record's 512 ids where it holds 64, 1,241 u32 where it
            // holds 793].
            assert_eq!(mtp_arena_bytes(248_320, 512), 190_249_156);
            assert_eq!(
                mtp_arena_bytes(248_320, 512),
                4 * (1_212_160 + 8 * 248_320 + 49_536 * 80 + 1_241 + 40_399_448)
            );
            assert_eq!(
                mtp_arena_bytes(248_320, 512) - mtp_arena_bytes(248_320, 64),
                141_399_832
            );
        }

        /// Qwen3.8's MTP layer as `mtp_of` reads the shared file.
        pub(super) fn draft(head_rows: HeadSet) -> MtpDraft {
            MtpDraft {
                source: MtpSource::File {
                    first_shard: "/m/mtp.gguf".into(),
                    bytes: 2_775_621_632,
                    borrows: Borrows {
                        embedding: true,
                        head: true,
                    },
                },
                layer: LayerSpec {
                    mixer: Mixer::Gqa(Gqa {
                        heads: 24,
                        kv_heads: 2,
                        head_dim: 256,
                        value_dim: 256,
                        rope: Rope {
                            mode: RopeMode::Imrope {
                                sections: [11, 11, 10, 0],
                            },
                            dims: 64,
                            base: 1e7,
                            yarn: None,
                            factors: false,
                        },
                        qk_norm: true,
                        o_norm: false,
                        out_gate: OutGate::Packed,
                        select: None,
                        window: None,
                        sinks: false,
                        value_scale: None,
                    }),
                    ffn: Ffn::Moe(Moe {
                        experts: 512,
                        top_k: 10,
                        expert_ff: 640,
                        latent: None,
                        pre_exp_norm: false,
                        post_exp_norm: None,
                        sum_norm: false,
                        act: Act::SwiGlu { limit: None },
                        router: Router {
                            score: Score::Softmax,
                            bias: false,
                            norm: models::RouterNorm::SelectedSum,
                            scale: 1.0,
                            hash: false,
                            groups: None,
                        },
                        shared: Some(Shared {
                            ff: 640,
                            act: Act::SwiGlu { limit: None },
                            sigmoid_gate: true,
                            out_norm: None,
                        }),
                    }),
                    residual: Residual::Hc,
                    extras: Vec::new(),
                },
                index: 48,
                hidden: 2560,
                vocab: 248_320,
                rms_eps: 1e-6,
                hc: Some(HcSpec {
                    streams: 4,
                    kind: HcKind::Gated { rank: 320 },
                }),
                input: MtpInput::Streams,
                head_norm: MtpHeadNorm::HcHead,
                head_rows,
            }
        }

        /// The shared file's 32 tensors as its header states them, in its
        /// (name) order: the statement's forms, the indexer's projections
        /// BF16 and its norms F32 [the header dump].
        pub(super) fn file() -> Vec<FileTensor> {
            let d = draft(HeadSet::Full);
            let mut out: Vec<FileTensor> = mtp_tensors(&d)
                .expect("the layer's statement")
                .into_iter()
                .map(|t| {
                    let (ty, dims) = t.form.clone().unwrap_or(match t.stem {
                        "indexer.q_proj.weight" => (GgmlType::BF16, vec![2560, 512]),
                        "indexer.k_proj.weight" => (GgmlType::BF16, vec![2560, 128]),
                        _ => (GgmlType::F32, vec![128]),
                    });
                    let values: u64 = dims.iter().product();
                    let nbytes = match ty {
                        GgmlType::Q8_0 => values / 32 * 34,
                        GgmlType::BF16 => values * 2,
                        _ => values * 4,
                    };
                    FileTensor {
                        name: t.name(d.index),
                        shard: 0,
                        ty,
                        dims,
                        nbytes,
                    }
                })
                .collect();
            out.sort_by(|a, b| a.name.cmp(&b.name));
            out
        }

        // PIN(2026-10-01): the MTP layer's card bytes [derived from the header dump's table: every
        // Q8_0 tensor but the injects in two planes of its file bytes, 2,766,827,520 B, of which
        // the routed stacks 3 x 891,289,600; the F32 tensors but the indexer's norms, 5,429,248 B;
        // the two injects widened to F32 [10240, 4], 2 x 163,840; so 98,715,648 dense and
        // 2,673,868,800 of experts, 2,772,584,448 resident; the uploads in the file's order, then
        // the injects, through the 2 MiB-granule heap: 2,785,017,856 B, rounding 12,433,408. The
        // store: 2 x 2 x 256 f16 a position. The head's map 248,320 x 4 B with the full head and
        // with a list of 40,960 rows alike: the list's rows are the target's `output`, read in
        // place].
        const DENSE: u64 = 98_715_648;
        const EXPERTS: u64 = 2_673_868_800;
        const ROUNDING: u64 = 12_433_408;
        const KV_4096: u64 = 8_388_608;
        const LIST_ROWS: usize = 40_960;
        const MAP: u64 = 993_280;

        #[test]
        fn mtp_stored_bf16_and_nvfp4_keep_their_types_and_scales() {
            let d = draft(HeadSet::Full);
            let mut stored = file();
            let mut scales = Vec::new();
            for f in &mut stored {
                if f.ty == GgmlType::Q8_0 {
                    f.ty = if f.name.contains("_exps.weight") {
                        scales.push(FileTensor {
                            name: f.name.replace(".weight", ".scale"),
                            shard: 0,
                            ty: GgmlType::F32,
                            dims: vec![512],
                            nbytes: 512 * 4,
                        });
                        GgmlType::NVFP4
                    } else if f.name.contains("_inject.weight") {
                        GgmlType::F32
                    } else {
                        GgmlType::BF16
                    };
                    f.nbytes = f.dims.iter().product::<u64>() / f.ty.blck_size().unwrap()
                        * f.ty.type_size().unwrap();
                }
            }
            stored.extend(scales);
            let m = MtpInputs::from_parts(d.clone(), &stored).unwrap();
            assert!(
                m.tensors
                    .iter()
                    .all(|t| !matches!(t.load, MtpLoad::Widened(_)))
            );
            let plan = m.draft_plan_at(4096, StoreRows::Least).unwrap().0;
            assert!(plan.violations().is_empty(), "{:?}", plan.violations());
            assert_eq!(plan.n_l, [512]);
            for t in &m.model.tensors {
                if !t.name.contains("indexer.") {
                    assert_ne!(t.role, Role::Unused, "{}", t.name);
                }
                if t.ty == GgmlType::BF16 {
                    assert!((m.model.bf16_words)(t));
                }
            }
            let scale = stored.pop().unwrap();
            assert!(
                MtpInputs::from_parts(d.clone(), &stored)
                    .unwrap_err()
                    .to_string()
                    .contains(&scale.name)
            );
            stored.push(scale);
            let f = stored
                .iter_mut()
                .find(|f| f.name.ends_with("attn_q.weight"))
                .unwrap();
            f.ty = GgmlType::F16;
            assert!(
                MtpInputs::from_parts(d, &stored)
                    .unwrap_err()
                    .to_string()
                    .contains("attn_q.weight")
            );
        }

        /// The Qwen4-35B-A3B UD-Q4_K_XL file's in-file MTP layer as the shard's header
        /// states it [the header dump: hidden 2,048, 16 heads over 2 key heads of 256,
        /// 256 experts of 512 with 8 used, a shared expert of 512, 4 streams at rank
        /// 256]: every matrix Q5_K, the two hyper-connection `[down | inject]` tails
        /// merged, the indexer's projections BF16.
        fn qwen4_in_file() -> (MtpDraft, Vec<FileTensor>) {
            let mut d = draft(HeadSet::Full);
            d.index = 40;
            d.hidden = 2048;
            d.hc = Some(HcSpec {
                streams: 4,
                kind: HcKind::Gated { rank: 256 },
            });
            let Mixer::Gqa(g) = &mut d.layer.mixer else {
                unreachable!("the scaffold's mixer is GQA");
            };
            g.heads = 16;
            let Ffn::Moe(m) = &mut d.layer.ffn else {
                unreachable!("the scaffold's FFN is MoE");
            };
            (m.experts, m.top_k, m.expert_ff) = (256, 8, 512);
            m.shared.as_mut().expect("a shared expert").ff = 512;
            use GgmlType::{BF16, F32, Q5_K};
            let table: [(&str, GgmlType, &[u64]); 30] = [
                ("attn_k.weight", Q5_K, &[2048, 512]),
                ("attn_k_norm.weight", F32, &[256]),
                ("attn_output.weight", Q5_K, &[4096, 2048]),
                ("attn_q.weight", Q5_K, &[2048, 8192]),
                ("attn_q_norm.weight", F32, &[256]),
                ("attn_v.weight", Q5_K, &[2048, 512]),
                ("ffn_down_exps.weight", Q5_K, &[512, 2048, 256]),
                ("ffn_down_shexp.weight", Q5_K, &[512, 2048]),
                ("ffn_gate_exps.weight", Q5_K, &[2048, 512, 256]),
                ("ffn_gate_inp.weight", F32, &[2048, 256]),
                ("ffn_gate_inp_shexp.weight", F32, &[2048]),
                ("ffn_gate_shexp.weight", Q5_K, &[2048, 512]),
                ("ffn_up_exps.weight", Q5_K, &[2048, 512, 256]),
                ("ffn_up_shexp.weight", Q5_K, &[2048, 512]),
                ("hc_attn_down_inject.weight", Q5_K, &[8192, 260]),
                ("hc_attn_norm.weight", F32, &[8192]),
                ("hc_attn_up.weight", Q5_K, &[256, 8192]),
                ("hc_ffn_down_inject.weight", Q5_K, &[8192, 260]),
                ("hc_ffn_norm.weight", F32, &[8192]),
                ("hc_ffn_up.weight", Q5_K, &[256, 8192]),
                ("indexer.k_norm.weight", F32, &[128]),
                ("indexer.k_proj.weight", BF16, &[2048, 128]),
                ("indexer.q_norm.weight", F32, &[128]),
                ("indexer.q_proj.weight", BF16, &[2048, 512]),
                ("nextn.eh_proj.weight", Q5_K, &[4096, 2048]),
                ("nextn.enorm.weight", F32, &[2048]),
                ("nextn.hc_head_down.weight", Q5_K, &[8192, 256]),
                ("nextn.hc_head_norm.weight", F32, &[8192]),
                ("nextn.hc_head_up.weight", Q5_K, &[256, 8192]),
                ("nextn.hnorm.weight", F32, &[8192]),
            ];
            let file = table
                .into_iter()
                .map(|(stem, ty, dims)| FileTensor {
                    name: format!("blk.40.{stem}"),
                    shard: 0,
                    ty,
                    dims: dims.to_vec(),
                    nbytes: dims.iter().product::<u64>() / ty.blck_size().unwrap()
                        * ty.type_size().unwrap(),
                })
                .collect();
            (d, file)
        }

        /// A tensor the load decodes first (a K-quant file's matrix, requantized to Q8_0,
        /// or a widened one) is held under the derived name its plan row carries, and
        /// every other tensor under its file name, which its plan row carries: the name
        /// the loader files the weight under (`Weights::insert_derived` takes a
        /// `derived.` name only) is the name the walks read, and the plan has a card
        /// row of it (`held_as_planned`'s lookup). Mutant: `held` giving
        /// `RequantQ8`'s file name.
        #[test]
        fn mtp_requantized_tensors_are_held_under_the_names_their_plan_rows_carry() {
            let (d, file) = qwen4_in_file();
            let m = MtpInputs::from_parts(d.clone(), &file).expect("the in-file layer's inputs");
            let (plan, _) = m.draft_plan_at(4096, StoreRows::Least).unwrap();
            assert!(plan.violations().is_empty(), "{:?}", plan.violations());
            let planned = |name: &str| {
                plan.rows
                    .iter()
                    .find(|r| m.model.tensors[r.tensor].name == name)
                    .map(|r| r.segments.iter().map(|s| s.resident_bytes).sum::<u64>())
            };
            // Every matrix of this file is Q5_K: the attention's, the experts', the
            // merged hyper-connection tails' among them are decoded at load.
            let requant: Vec<&str> = m
                .tensors
                .iter()
                .filter(|t| matches!(t.load, MtpLoad::RequantQ8(_)))
                .map(|t| t.stem)
                .collect();
            for stem in [
                "attn_q.weight",
                "ffn_gate_exps.weight",
                "hc_attn_down_inject.weight",
                "nextn.eh_proj.weight",
            ] {
                assert!(requant.contains(&stem), "{stem} in {requant:?}");
            }
            let mut bad = Vec::new();
            for t in m.tensors.iter().filter(|t| t.load != MtpLoad::Unread) {
                let held = t.held(d.index);
                let decoded = matches!(t.load, MtpLoad::Widened(_) | MtpLoad::RequantQ8(_));
                if decoded != held.starts_with("derived.") {
                    bad.push(format!("{} is held as {held}", t.name(d.index)));
                }
                if !planned(&held).is_some_and(|bytes| bytes > 0) {
                    bad.push(format!("{held}: the draft's plan has no card row of it"));
                }
            }
            // The merged tails' f32 injects, which the loader splits out of them.
            for sub in ["attn", "ffn"] {
                let inject = mtp_widened(d.index, &format!("hc_{sub}_inject.weight"));
                if !planned(&inject).is_some_and(|bytes| bytes > 0) {
                    bad.push(format!("{inject}: the draft's plan has no card row of it"));
                }
            }
            assert!(bad.is_empty(), "{}", bad.join("\n"));
        }

        /// The draft's plan counts what its load holds on the card, the split's padding
        /// included, for both files the Qwen4-35B-A3B draft is read from: the UD-Q4_K_XL file's
        /// own layer (every matrix Q5_K, requantized to Q8_0 planes at load) and the Q8_0 sidecar
        /// `mtp-Qwen4-35B-A3B-Q8_0.gguf` (the same tensors, every matrix Q8_0 [its header]).
        /// Both hold each merged `[down | inject]` tail, 260 rows of 8,192, in Q8_0 planes, which
        /// the split pads to 272 rows: 2 × 12 × 8,704 = 208,896 B past the tails' own rows. The
        /// pin is what a GB10's load of either file holds [measured: `resident weights, store
        /// and row map hold [913016832, …] bytes`, beside the 912,807,936 of a plan without the
        /// pad rows]. A BF16 tail keeps its down rows alone and the plan has no pad row of it:
        /// 912,807,936 − 2 × 2,263,040 (the tails in Q8_0) + 2 × 4,259,840 (in BF16) =
        /// 916,801,536 [derived]. Mutants: the pad row left out (912,807,936 for both files), or
        /// pushed for a BF16 tail too (917,010,432).
        #[test]
        fn mtp_plan_counts_the_bytes_the_split_holds() {
            let (d, in_file) = qwen4_in_file();
            let retyped = |pick: &dyn Fn(&FileTensor) -> bool, ty: GgmlType| -> Vec<FileTensor> {
                let mut file = in_file.clone();
                for f in file.iter_mut().filter(|f| pick(f)) {
                    f.ty = ty;
                    f.nbytes = f.dims.iter().product::<u64>() / ty.blck_size().unwrap()
                        * ty.type_size().unwrap();
                }
                file
            };
            let sidecar = retyped(&|f| f.ty == GgmlType::Q5_K, GgmlType::Q8_0);
            let bf16_tails = retyped(&|f| f.name.ends_with("_down_inject.weight"), GgmlType::BF16);
            let held = |file: &[FileTensor]| {
                let m = MtpInputs::from_parts(d.clone(), file).expect("the draft's inputs");
                let (plan, _) = m.draft_plan_at(4096, StoreRows::Least).unwrap();
                assert!(plan.violations().is_empty(), "{:?}", plan.violations());
                let pads = ["attn", "ffn"]
                    .iter()
                    .map(|sub| mtp_split_pad(d.index, &format!("hc_{sub}_down_inject.weight")))
                    .filter(|pad| m.model.tensors.iter().any(|t| t.name == *pad))
                    .count();
                let c = &plan.cards[0];
                (c.dense_bytes + c.expert_bytes, pads)
            };
            assert_eq!(
                held(&in_file),
                (913_016_832, 2),
                "the UD-Q4_K_XL file's own layer"
            );
            assert_eq!(held(&sidecar), (913_016_832, 2), "the Q8_0 sidecar");
            assert_eq!(held(&bf16_tails), (916_801_536, 0), "BF16 merged tails");
        }

        #[test]
        fn mtp_router_parts_use_one_resident_type() {
            let mut mismatches = Vec::new();
            for (router, shared, raw) in [
                (GgmlType::BF16, GgmlType::BF16, true),
                (GgmlType::BF16, GgmlType::F32, false),
                (GgmlType::F32, GgmlType::BF16, false),
                (GgmlType::F32, GgmlType::F32, false),
            ] {
                let mut stored = file();
                let parts = [
                    ("blk.48.ffn_gate_inp.weight", router),
                    ("blk.48.ffn_gate_inp_shexp.weight", shared),
                    ("blk.48.attn_q.weight", GgmlType::BF16),
                ];
                for (name, ty) in parts {
                    let f = stored.iter_mut().find(|f| f.name == name).unwrap();
                    f.ty = ty;
                    f.nbytes = f.dims.iter().product::<u64>() * ty.type_size().unwrap();
                }
                let m = MtpInputs::from_parts(draft(HeadSet::Full), &stored).unwrap();
                let plan = m.draft_plan_at(4096, StoreRows::Least).unwrap().0;
                assert!(plan.violations().is_empty(), "{:?}", plan.violations());
                for (name, ty) in parts {
                    let row = plan
                        .rows
                        .iter()
                        .find(|r| m.model.tensors[r.tensor].name == name)
                        .unwrap();
                    let t = &m.model.tensors[row.tensor];
                    assert_eq!(t.ty, ty);
                    let words = raw || name == "blk.48.attn_q.weight";
                    let (format, bytes) = match (ty, words) {
                        (GgmlType::BF16, true) => (CardFormat::Bf16Raw, 2),
                        (GgmlType::BF16, false) => (CardFormat::Bf16AsF32, 4),
                        _ => (CardFormat::F32, 4),
                    };
                    let want_bytes = t.dims.iter().product::<u64>() * bytes;
                    assert_eq!(row.segments.len(), 1);
                    let s = &row.segments[0];
                    if s.device != Device::Card(0)
                        || s.format != placement::Format::Card(format)
                        || s.resident_bytes != want_bytes
                    {
                        mismatches.push(format!(
                            "router={router:?} shared={shared:?} {name}: {s:?}, \
                             want {format:?} {want_bytes} bytes on card 0"
                        ));
                    }
                }
            }
            assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
        }

        fn list(n: usize) -> HeadSet {
            HeadSet::List {
                ids: (0..n as u32).map(|i| i * 6).collect::<Vec<_>>().into(),
                digest: [7; 32],
                lead: None,
            }
        }

        /// The draft's plan on its own card at 4,096 positions: every tensor
        /// once, the loaded ones on the card, the unread and the widened
        /// files' tensors nowhere, all 512 experts on the card; its bytes as
        /// derived, the same with the full head and with a list of 40,960
        /// rows.
        #[test]
        fn mtp_card_bytes() {
            for rows in [HeadSet::Full, list(LIST_ROWS)] {
                let with_list = matches!(rows, HeadSet::List { .. });
                let m = MtpInputs::from_parts(draft(rows), &file()).expect("the draft's inputs");
                let plan = placement::plan_routed(
                    &m.model,
                    &m.machine,
                    4096,
                    &m.kv,
                    &PlanLevers::default(),
                    RoutedRule::PerType(CardFormat::of_routed),
                )
                .expect("the draft's plan");
                assert!(plan.violations().is_empty(), "{:?}", plan.violations());
                assert_eq!(plan.n_l, [512]);
                let c = &plan.cards[0];
                assert_eq!(
                    (c.dense_bytes, c.expert_bytes, c.rounding_bytes, c.kv_bytes),
                    (DENSE, EXPERTS, ROUNDING, KV_4096),
                    "list {with_list}"
                );
                assert_eq!(m.map_bytes, MAP, "list {with_list}");
                assert_eq!(plan.rows.len(), 32 + 2, "list {with_list}");
                for r in &plan.rows {
                    let t = &m.model.tensors[r.tensor];
                    let want = if t.role == Role::Unused {
                        Device::Unused
                    } else {
                        Device::Card(0)
                    };
                    assert!(
                        r.segments.iter().all(|s| s.device == want),
                        "{} {:?}",
                        t.name,
                        r.segments
                    );
                }
                let unused: Vec<&str> = m
                    .model
                    .tensors
                    .iter()
                    .filter(|t| t.role == Role::Unused)
                    .map(|t| t.name.as_str())
                    .collect();
                assert_eq!(unused.len(), 6, "{unused:?}");
                assert!(
                    m.model
                        .tensors
                        .iter()
                        .any(|t| t.name == mtp_widened(48, "hc_ffn_inject.weight")
                            && t.ty == GgmlType::F32)
                );
            }
        }

        /// The statement's loads: 26 on the card, the two injects widened,
        /// the indexer's four unread.
        #[test]
        fn mtp_statement_loads() {
            let t = mtp_tensors(&draft(HeadSet::Full)).expect("the statement");
            let count = |f: fn(&MtpLoad) -> bool| t.iter().filter(|x| f(&x.load)).count();
            assert_eq!(t.len(), 32);
            assert_eq!(count(|l| matches!(l, MtpLoad::Card(_))), 26);
            assert_eq!(count(|l| matches!(l, MtpLoad::Widened(_))), 2);
            assert_eq!(count(|l| matches!(l, MtpLoad::Unread)), 4);
        }

        // PIN(2026-10-22): F32 injects load directly; BF16 injects require normalization.
        #[test]
        fn a_draft_tensor_of_another_form_absent_or_foreign_is_refused() {
            let err = |f: Vec<FileTensor>| {
                MtpInputs::from_parts(draft(HeadSet::Full), &f)
                    .expect_err("refused")
                    .to_string()
            };
            let mut f = file();
            f.iter_mut()
                .find(|t| t.name == "blk.48.hc_attn_inject.weight")
                .expect("the inject")
                .ty = GgmlType::BF16;
            assert!(
                err(f).contains("tensor blk.48.hc_attn_inject.weight: is bf16 [10240, 4]"),
                "type"
            );
            let mut f = file();
            f.retain(|t| t.name != "blk.48.nextn.eh_proj.weight");
            assert!(
                err(f).contains("tensor blk.48.nextn.eh_proj.weight: is not in the draft file"),
                "absent"
            );
            let mut f = file();
            f.retain(|t| !t.name.contains("indexer."));
            assert!(
                MtpInputs::from_parts(draft(HeadSet::Full), &f).is_ok(),
                "a file without the unread indexer reads"
            );
            let mut f = file();
            f.push(FileTensor {
                name: "output.weight".to_string(),
                shard: 0,
                ty: GgmlType::Q8_0,
                dims: vec![2560, 248_320],
                nbytes: 675_430_400,
            });
            assert!(
                err(f).contains("tensor output.weight: is in the draft file and is none"),
                "foreign"
            );
        }

        /// The vocabulary digest: the synthetic header's two tokens, "a" and
        /// "b", each as its length (u64, LE) and bytes. The same constant
        /// is `tools/ref/draft-vocab.py --self-test`'s.
        #[test]
        fn vocab_digest_of_two_tokens() {
            let path = header("vocab-digest", "qwen4exp", &[], &[]);
            let split = gguf::Split::open(&path).expect("the synthetic header opens");
            let got = vocab_sha256(&split).expect("the digest");
            let _ = std::fs::remove_file(&path);
            assert_eq!(
                hex(&got),
                "cf6ab613e3942391f88ed698557e1680f160bd10e88c6b668c50360c10930e2b"
            );
        }
    }

    /// The multi-slot plans ([`super::PlanInputs::plan_with_slots`],
    /// [`super::PlanInputs::plan_mtp_with_slots`]) on a synthetic file of
    /// four layers — three delta layers, the PLE site on the second, and a
    /// selecting attention layer — every routed expert on the host, beside
    /// the MTP draft of the shared file.
    mod slots {
        use std::num::NonZeroU64;

        use bloomery_levers::KvHost;

        use gguf::GgmlType;
        use models::headpick::HeadSet;
        use models::{
            Act, Arch, ChatSpec, DeltaKind, DeltaRule, EngramSpec, Extra, Ffn, GdnGate, Gqa,
            HcKind, HcSpec, KHeadMap, LayerSpec, Mixer, ModelSpec, Moe, NgramRule, OutGate,
            PoolRule, Residual, Rope, RopeMode, Router, Score, Selector, Shared,
        };

        use super::super::{
            Beside, Experts, KvLayout, MtpInputs, PlaceError, PlanInputs, ROUTE_UNIT_RESERVE,
            RouteForm, StoreRows, StoreWhy, UBATCH_PLANNED, card_route_run, draft_card_bytes,
            machine_bp, route_unit_bytes, slot_resident_bytes, tier_batch_of, widen_card_route,
        };
        use super::mtp::{draft, file};
        use crate::placement::workstation::HostRead;
        use crate::placement::{
            self, Card, CardFormat, Host, KvBytes, Machine, ModelTensor, ModelTensors, Node,
            PlacementError, Plan, PlanLevers, Role, RoutedRule, UnifiedPool,
        };

        const CTX: u64 = 4096;
        const LAYERS: usize = 4;

        /// The file's description: the stores' terms of the qwen38 layer
        /// test's layout (three GDN layers and a selecting attention layer,
        /// the PLE site on layer 1, four hyper-connection streams); the rest
        /// Qwen3.8's, which no plan reads.
        fn description() -> ModelSpec {
            let rope = Rope {
                mode: RopeMode::Imrope {
                    sections: [11, 11, 10, 0],
                },
                dims: 64,
                base: 1e7,
                yarn: None,
                factors: false,
            };
            let gdn = Mixer::DeltaRule(DeltaRule {
                kind: DeltaKind::Gdn {
                    khead_map: KHeadMap::Tiled,
                    gate: GdnGate::Sigmoid,
                },
                k_heads: 16,
                v_heads: 48,
                d: 128,
                conv: 4,
            });
            let attention = Mixer::Gqa(Gqa {
                heads: 16,
                kv_heads: 2,
                head_dim: 256,
                value_dim: 256,
                rope,
                qk_norm: true,
                o_norm: false,
                out_gate: OutGate::Packed,
                select: Some(Selector::TokenPool {
                    heads: 4,
                    d: 128,
                    top_k: 2048,
                    pool: 4,
                    rule: PoolRule::Mean { rope },
                }),
                window: None,
                sinks: false,
                value_scale: None,
            });
            let layer = |l: usize, mixer: Mixer| LayerSpec {
                mixer,
                ffn: Ffn::Moe(Moe {
                    experts: 512,
                    top_k: 10,
                    expert_ff: 640,
                    latent: None,
                    pre_exp_norm: false,
                    post_exp_norm: None,
                    sum_norm: false,
                    act: Act::SwiGlu { limit: None },
                    router: Router {
                        score: Score::Softmax,
                        bias: false,
                        norm: models::RouterNorm::SelectedSum,
                        scale: 1.0,
                        hash: false,
                        groups: None,
                    },
                    shared: Some(Shared {
                        ff: 640,
                        act: Act::SwiGlu { limit: None },
                        sigmoid_gate: true,
                        out_norm: None,
                    }),
                }),
                residual: Residual::Hc,
                extras: if l == 1 { vec![Extra::Ple] } else { Vec::new() },
            };
            ModelSpec {
                arch: Arch::Qwen4Exp,
                hidden: 2560,
                vocab: 248_320,
                ctx_train: 262_144,
                rms_eps: 1e-6,
                layers: vec![
                    layer(0, gdn.clone()),
                    layer(1, gdn.clone()),
                    layer(2, gdn),
                    layer(3, attention),
                ],
                mtp: Vec::new(),
                hc: Some(HcSpec {
                    streams: 4,
                    kind: HcKind::Gated { rank: 320 },
                }),
                engram: Some(EngramSpec {
                    heads: 4,
                    max_ngram: 3,
                    key_length: 256,
                    rule: NgramRule::Ple {
                        eos: 0,
                        image: None,
                        conv: 4,
                        dilation: 3,
                    },
                }),
                encoder: None,
                logit_epilogue: None,
                chat: ChatSpec {
                    pre: String::new(),
                    template: None,
                    tools: None,
                    reasoning: None,
                },
                loop_: None,
            }
        }

        /// A head of 256 rows over 2,560 values in Q8_0's blocks: what the passes' heads
        /// ([`PlanInputs::pass_heads`]) are counted from.
        fn head_tensor() -> ModelTensor {
            ModelTensor {
                name: "output.weight".to_string(),
                shard: 0,
                layer: None,
                role: Role::Head,
                ty: GgmlType::Q8_0,
                dims: vec![2560, 256],
                file_bytes: 2560 / 32 * 34 * 256,
                gathered_rows: None,
            }
        }

        /// The plan's inputs: a norm a layer and the head for the tensors, and the file's
        /// description ([`description`]).
        fn inputs() -> PlanInputs {
            let spec = description();
            let kv = KvLayout::of_spec(&spec).expect("the description's layout");
            let tensors = (0..LAYERS)
                .map(|l| ModelTensor {
                    name: format!("blk.{l}.attn_norm.weight"),
                    shard: 0,
                    layer: Some(l),
                    role: Role::Attention,
                    ty: GgmlType::F32,
                    dims: vec![2560],
                    file_bytes: 2560 * 4,
                    gathered_rows: None,
                })
                .chain([head_tensor()])
                .collect();
            PlanInputs {
                model: ModelTensors {
                    tensors,
                    layers: LAYERS,
                    experts: 512,
                    experts_used: 10,
                    bf16_words: |_| false,
                    dense_slab: None,
                },
                spec,
                kv,
                room: (u64::MAX, HostRead::Given),
                row_source: placement::RowTableSource::Split,
                arena: None,
                kv_host_page: None,
                captures: None,
            }
        }

        /// The layout's declared rooms hold exactly its positional rows: every attention layer's
        /// buffers sum to the size rule's rows in either cache format, a delta layer holds none,
        /// and the host-able part is the planes alone.
        ///
        /// FAIL-first: a pooled buffer of `per: pool + 1` (or the q8 scales row `head / 8`)
        /// disagrees with `attention_bytes` at the first context.
        #[test]
        fn the_declared_rooms_are_the_positional_rows() {
            for q8 in [false, true] {
                let kv = inputs().kv.in_q8_if(q8);
                let rooms = kv.rooms().expect("the selector's layout declares rooms");
                for layer in 0..LAYERS {
                    for ctx in [0u64, 1, 4, 5, 4_096, 262_144] {
                        let (rows, host) = match kv.kinds[layer] {
                            super::Kind::Attention => (
                                kv.attention_bytes(layer, ctx).0,
                                runtime::stores::kv_plane_bytes(kv.kv_heads, kv.head_dim, q8, ctx),
                            ),
                            super::Kind::DeltaRule => (0, 0),
                        };
                        assert_eq!(
                            rooms.bytes(layer, ctx),
                            rows,
                            "q8 {q8} layer {layer} ctx {ctx}"
                        );
                        assert_eq!(rooms.host_able(layer, ctx), host);
                    }
                }
            }
        }

        /// Every positional buffer rounds independently on every resident
        /// slot, including the draft's planes; the shared spare counts once.
        /// A layout that declares no rooms (plain buffers) pads nothing, under every backing: the
        /// plan of a file without the selector does not refuse.
        #[test]
        fn a_layout_without_rooms_pads_nothing() {
            let mut inputs = inputs();
            inputs.kv.rooms = None;
            for kv in [KvHost::Off, KvHost::Spill, KvHost::All] {
                let padding = inputs
                    .room_padding(4096, 4, true, 2 << 20, kv)
                    .expect("a layout without rooms pads");
                assert_eq!(padding, 0, "{kv:?}");
            }
        }

        /// The reserve is part of admission even with no expert stream.
        #[test]
        fn room_padding_counts_each_buffer_each_slot_and_one_spare() {
            for q8 in [false, true] {
                let mut inputs = inputs();
                inputs.kv = inputs.kv.in_q8_if(q8);
                for ctx in [16u64, 17, 4096, 16896] {
                    let values = 2 * ctx * 256;
                    let planes = if q8 {
                        vec![values, values / 16, values, values / 16]
                    } else {
                        vec![2 * values; 2]
                    };
                    let pooled = ctx.div_ceil(4) * 128 * 2;
                    for page in [65536u64, 2 << 20] {
                        for slots in [1u64, 16] {
                            for drafts in [false, true] {
                                let mut buffers = planes.clone();
                                buffers.push(pooled);
                                if drafts {
                                    buffers.extend(&planes);
                                }
                                let raw: u64 = buffers.iter().sum();
                                let whole: u64 = buffers
                                    .iter()
                                    .map(|&n| {
                                        if n.is_multiple_of(page) {
                                            n
                                        } else {
                                            n + page - n % page
                                        }
                                    })
                                    .sum();
                                let padding = inputs
                                    .room_padding(ctx, slots, drafts, page, KvHost::Off)
                                    .expect("room padding");
                                assert_eq!(
                                    raw * slots + padding,
                                    whole * slots + page,
                                    "q8 {q8}, ctx {ctx}, page {page}, slots {slots}, drafts {drafts}"
                                );
                            }
                        }
                    }
                }
            }
            let mut inputs = inputs();
            inputs.kv = inputs.kv.in_q8_if(true);
            let (ctx, slots, page) = (16, 16, 2 << 20);
            let drafts = false;
            let padding = inputs
                .room_padding(ctx, slots, drafts, page, KvHost::Off)
                .expect("padding");
            let mut machine = machine();
            inputs
                .reserve_room(&mut machine, (ctx, slots, drafts), page, KvHost::Off)
                .expect("reserve");
            let levers = PlanLevers::default();
            let plan = inputs
                .plan_with_slots(&machine, (ctx, 1), &levers, Experts::Host, slots as usize)
                .expect("admitted plan");
            assert_eq!(plan.cards[0].reserve_bytes, padding);
            let budget = plan.cards[0].bytes();
            drop(plan);
            machine.cards[0].usable_bytes = budget - 1;
            assert!(
                inputs
                    .plan_with_slots(&machine, (ctx, 1), &levers, Experts::Host, slots as usize)
                    .is_err(),
                "one byte below the whole load refuses admission"
            );
            machine.cards[0].usable_bytes = budget;
            assert!(
                inputs
                    .plan_with_slots(&machine, (ctx, 1), &levers, Experts::Host, slots as usize)
                    .is_ok(),
                "the exact whole-load budget admits"
            );
            let drafts = true;
            for (ctx, slots, page) in [
                (u64::MAX, 1, 4096),
                (16, u64::MAX, 2 << 20),
                (16, 1, u64::MAX),
            ] {
                let e = inputs
                    .room_padding(ctx, slots, drafts, page, KvHost::Off)
                    .expect_err("overflow refuses");
                assert!(
                    matches!(e, PlacementError::CardBytesPastU64 { ref card } if card == "room-backed stores")
                );
            }
        }

        /// One stage card reserves exactly [`PlanInputs::room_padding`]; with the stage split over
        /// two cards each card reserves its own layers' rounding and its own spare page, the
        /// draft's planes on the first. The attention layer (3) is the only room layer, so the
        /// card that holds it pays the rooms and the other pays none.
        #[test]
        fn each_card_that_holds_rooms_reserves_its_own_padding() {
            let (ctx, slots, page) = (4096u64, 4u64, 2u64 << 20);
            let reserved = |m: &Machine| -> Vec<u64> {
                m.cards
                    .iter()
                    .map(|c| c.reserves.iter().map(|r| r.1).sum())
                    .collect()
            };
            let two = |cut: usize| {
                let mut m = machine();
                let mut second = m.cards[0].clone();
                m.cards[0].layers = 0..cut;
                m.cards[0].head = false;
                second.layers = cut..LAYERS;
                m.cards.push(second);
                m
            };
            for q8 in [false, true] {
                let mut inputs = inputs();
                inputs.kv = inputs.kv.in_q8_if(q8);
                for drafts in [false, true] {
                    let mut one = machine();
                    inputs
                        .reserve_room(&mut one, (ctx, slots, drafts), page, KvHost::Off)
                        .expect("one card");
                    let whole = inputs
                        .room_padding(ctx, slots, drafts, page, KvHost::Off)
                        .expect("padding");
                    assert_eq!(
                        reserved(&one),
                        vec![whole],
                        "one card, q8 {q8}, drafts {drafts}"
                    );

                    // The room layer on the second card: the first holds the draft only.
                    let mut split = two(LAYERS - 1);
                    inputs
                        .reserve_room(&mut split, (ctx, slots, drafts), page, KvHost::Off)
                        .expect("two cards");
                    let got = reserved(&split);
                    let rooms = inputs.kv.rooms().expect("rooms");
                    let layer = slots
                        * bloomery_placement::slots::layer_padding(
                            rooms,
                            3,
                            ctx,
                            (page, None),
                            KvHost::Off,
                        )
                        .expect("layer");
                    assert_eq!(
                        got[1],
                        layer + page,
                        "second card, q8 {q8}, drafts {drafts}"
                    );
                    let draft = whole - layer - page;
                    assert_eq!(
                        got[0],
                        if drafts { draft + page } else { 0 },
                        "first card, q8 {q8}, drafts {drafts}"
                    );
                }
            }
        }

        /// The layout the description gives is the one `qwen38_layer_bytes` pins layer by layer: a
        /// GDN layer's state lane and stamp, verify record, conv ring and carry, the PLE ring on
        /// layer 1, the selecting layer's K/V and pooled keys at a context of whole pools and one
        /// past and its raw key ring.
        #[test]
        fn the_description_gives_the_qwen38_layer_bytes() {
            let kv = KvLayout::of_spec(&description()).expect("the description's layout");
            assert_eq!(kv.layer_bytes(0, 4096), 3_596_288 + 294_916 + 530_448);
            assert_eq!(
                kv.layer_bytes(1, 4096),
                3_596_288 + 294_916 + 530_448 + 696_320
            );
            assert_eq!(kv.layer_bytes(2, 4096), 3_596_288 + 294_916 + 530_448);
            assert_eq!(kv.layer_bytes(3, 4096), 4096 * 2048 + 1024 * 256 + 2816);
            assert_eq!(kv.layer_bytes(3, 4097), 4097 * 2048 + 1025 * 256 + 2816);
            assert_eq!(kv.layer_bytes(4, 4096), 0);
            assert_eq!(kv.stage_position_bytes(4096), 64 * 4 * 4096);
        }

        /// One card running every layer, with room for every plan here; a
        /// host with no bound.
        fn machine() -> Machine {
            Machine {
                cards: vec![Card {
                    name: "card".to_string(),
                    tier_leg: None,
                    device: None,
                    usable_bytes: 1 << 40,
                    context_bytes: 0,
                    scratch_bytes: 0,
                    margin_bytes: 0,
                    granule_bytes: NonZeroU64::new(2 << 20).expect("2 MiB"),
                    free_bytes: None,
                    held_by: None,
                    layers: 0..LAYERS,
                    head: true,
                    token_embedding: false,
                    reserve_only: false,
                    reserves: Vec::new(),
                }],
                tiers: Vec::new(),
                nodes: vec![Node {
                    host: Host {
                        usable_bytes: u64::MAX,
                        reserves: Vec::new(),
                    },
                    unified: None,
                }],
            }
        }

        /// `kv`'s per-layer bytes and shadows times `slots`, each its own
        /// product: the sum the plans are held to, written apart from the
        /// placement's view.
        struct Times<'a> {
            kv: &'a dyn KvBytes,
            slots: u64,
        }

        impl KvBytes for Times<'_> {
            fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
                self.kv.layer_bytes(layer, ctx_max) * self.slots
            }

            fn shadow_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
                self.kv.shadow_bytes(layer, ctx_max) * self.slots
            }

            /// One copy for every slot: the slots read one stage's rows.
            fn stage_position_bytes(&self, ctx_max: u64) -> u64 {
                self.kv.stage_position_bytes(ctx_max)
            }
        }

        /// The target's plan of `slots` slots: each layer's bytes times the
        /// slots, the bytes beside the stores of every slot past the first
        /// reserved with `reserve` and in the card's kv class, and the
        /// passes' heads of a load `drafted` or not reserved with them and in
        /// the card's prompt term.
        fn target<'a>(
            inputs: &'a PlanInputs,
            machine: &'a Machine,
            (slots, drafted): (u64, bool),
            reserve: u64,
        ) -> Plan<'a> {
            let heads = inputs
                .pass_heads_bytes(machine, slots as usize, drafted)
                .expect("the passes' heads");
            let rows = (slot_resident_bytes(&inputs.spec) + 120) * (slots - 1);
            let kv = Times {
                kv: &inputs.kv,
                slots,
            };
            let levers = PlanLevers::default();
            // The want steps its slots as one pass, as the plan under test
            // does: the host totals count them as the arena floor's columns.
            let mut plan = inputs
                .target_of(
                    machine,
                    (CTX, UBATCH_PLANNED),
                    &levers,
                    Experts::Host,
                    Beside::reserve(reserve + rows + heads).slots(slots as usize),
                    &kv,
                )
                .expect("the target's plan");
            plan.cards[0].grow_kv(rows);
            plan.cards[0].grow_prompt(heads);
            plan
        }

        /// The draft's plan of `slots` slots, its store times the slots, and
        /// the bytes it adds to the target's card.
        fn draft_of(mtp: &MtpInputs, slots: u64, rows: StoreRows) -> (Plan<'_>, u64) {
            let kv = Times { kv: &mtp.kv, slots };
            let plan = placement::plan_routed(
                &mtp.model,
                &mtp.machine,
                CTX,
                &kv,
                &PlanLevers::default(),
                RoutedRule::PerType(CardFormat::of_routed),
            )
            .expect("the draft's plan");
            let bytes = draft_card_bytes(&plan.cards[0], mtp.map_bytes) + mtp.arena_bytes_at(rows);
            (plan, bytes)
        }

        fn view(p: &Plan<'_>) -> String {
            format!(
                "{:?}",
                (
                    &p.rows,
                    &p.cards,
                    &p.host,
                    p.nvme_bytes,
                    &p.n_l,
                    &p.tier_n_l,
                    p.ctx_max,
                    &p.card_budget
                )
            )
        }

        /// At 1, 2 and 4 slots, the plain plan and the drafted plan's target
        /// and draft are the plans of each layer's bytes times the slots and
        /// the bytes beside the stores times the slots past the first, the
        /// target plan without and with the draft
        /// ([`PlanInputs::plan_target`]) being the plain plan and the
        /// drafted plan's target; and each plan's kv classes are
        /// `SeqTerms::plan_kv` of the slots.
        #[test]
        fn slot_plans_count_every_term_per_slot() {
            let mut verifying = inputs();
            let (inputs, machine) = (inputs(), machine());
            assert_eq!(
                inputs.seq_terms(None).beside,
                slot_resident_bytes(&inputs.spec) + 120
            );
            verifying.spec.arch = Arch::Qwen35Moe;
            for verifies in [false, true] {
                verifying.kv = KvLayout::of_spec_verifying(&verifying.spec, verifies).unwrap();
                assert_eq!(
                    verifying.seq_terms(None).beside - slot_resident_bytes(&verifying.spec),
                    if verifies { 120 } else { 0 },
                    "each verifying delta store holds one replay table"
                );
            }
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            for (n, columns) in [(1, 4), (2, 8), (4, 8)] {
                let slots = n as u64;
                let plain = inputs
                    .plan_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        Experts::Host,
                        n,
                    )
                    .expect("the plan");
                let want = target(&inputs, &machine, (slots, false), 0);
                assert_eq!(view(&plain), view(&want), "{n} slots");
                let got = inputs
                    .plan_target(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        Experts::Host,
                        None,
                        n,
                    )
                    .expect("the target plan");
                assert_eq!(view(&got), view(&want), "{n} slots: the target plan");
                assert_eq!(
                    plain.cards[0].kv_bytes,
                    inputs.seq_terms(None).plan_kv(CTX, slots),
                    "{n} slots"
                );
                let drafted = inputs
                    .plan_mtp_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        &mtp,
                        Experts::Host,
                        n,
                    )
                    .expect("the drafted plan");
                let (draft_want, reserve) = draft_of(&mtp, slots, drafted.store);
                assert_eq!(view(&drafted.draft), view(&draft_want), "{n} slots");
                let mut want = target(&inputs, &machine, (slots, true), reserve);
                want.host.arena_columns = columns;
                assert_eq!(view(&drafted.plan), view(&want), "{n} slots");
                let got = inputs
                    .plan_target(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        Experts::Host,
                        Some(&mtp),
                        n,
                    )
                    .expect("the drafted target plan");
                assert_eq!(
                    view(&got),
                    view(&want),
                    "{n} slots: the drafted target plan"
                );
                assert_eq!(
                    drafted.plan.cards[0].kv_bytes + drafted.draft.cards[0].kv_bytes,
                    inputs.seq_terms(Some(&mtp)).plan_kv(CTX, slots),
                    "{n} slots"
                );
            }
        }

        /// A card's headroom and its terms: the plan's `headroom_bytes`, and
        /// the card's usable bytes (capped as the plan capped them) less
        /// every term the plan counts on it, written from the fields.
        fn headroom(p: &Plan<'_>) -> (i128, i128) {
            let t = &p.cards[0];
            let terms = t.dense_bytes
                + t.expert_bytes
                + t.rounding_bytes
                + t.kv_bytes
                + t.stage_rows_bytes
                + t.scratch_bytes
                + t.context_bytes
                + t.reserve_bytes
                + t.prompt_bytes;
            (
                t.headroom_bytes,
                i128::from(p.usable_bytes(&p.machine.cards[0])) - i128::from(terms),
            )
        }

        /// `inputs` with a routed Q4_K stack on every layer, 512 experts of
        /// 24,576 rows of 2,560 values (35,389,440 B an expert, 72.5 GB in
        /// all): more than plan (b′)'s two cards hold, so the stage card,
        /// the tier card and the host each keep some.
        fn routed(mut inputs: PlanInputs) -> PlanInputs {
            for l in 0..LAYERS {
                inputs.model.tensors.push(ModelTensor {
                    name: format!("blk.{l}.ffn_gate_exps.weight"),
                    shard: 0,
                    layer: Some(l),
                    role: Role::RoutedExperts,
                    ty: GgmlType::Q4_K,
                    dims: vec![2560, 24_576, 512],
                    file_bytes: 512 * 24_576 * 10 * 144,
                    gathered_rows: None,
                });
            }
            inputs
        }

        #[test]
        fn drafted_slot_plans_floor_the_arena_for_every_verify_row() {
            let mut machine = machine();
            machine.cards[0].usable_bytes = 8 << 30;
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            for experts in [Experts::Host, Experts::Card] {
                for (n, columns) in [(2, 8), (1, 4), (4, 8)] {
                    let mut inputs = routed(inputs());
                    let (room, slot_set, lane_slots) = {
                        let drafted = inputs
                            .plan_mtp_with_slots(
                                &machine,
                                (CTX, UBATCH_PLANNED.min(CTX)),
                                &levers,
                                &mtp,
                                experts,
                                n,
                            )
                            .expect("the resident plan");
                        let plan = &drafted.plan;
                        let floor = placement::ArenaFloor::of(plan).expect("the arena floor");
                        assert_eq!(floor.columns, columns, "{experts:?}, {n} slots");
                        assert!(floor.slot_set > 0);
                        let lane_slots = if experts == Experts::Card { 5 } else { 0 };
                        assert_eq!(floor.lane_slots, lane_slots);
                        (
                            placement::workstation::HostNeed::of(plan, 0).bytes()
                                - plan.host.expert_bytes / 32,
                            floor.slot_set,
                            lane_slots,
                        )
                    };
                    inputs.room = (room, HostRead::Given);
                    let old_arena = 37 * slot_set;
                    let slots = 10 * columns + lane_slots;
                    let arena = slots * slot_set;
                    inputs.arena = Some(old_arena);
                    match inputs.plan_mtp_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        &mtp,
                        experts,
                        n,
                    ) {
                        Err(PlaceError::Placement(PlacementError::NvTierArenaUnder {
                            arena: got,
                            least,
                        })) => {
                            assert_eq!(got, old_arena);
                            assert_eq!(
                                (least.columns, least.slots, least.bytes),
                                (columns, slots, arena)
                            );
                        }
                        other => panic!(
                            "{experts:?}, {n} slots: not the arena's refusal: {:?}",
                            other.err()
                        ),
                    }
                    inputs.arena = Some(arena);
                    let drafted = inputs
                        .plan_mtp_with_slots(
                            &machine,
                            (CTX, UBATCH_PLANNED.min(CTX)),
                            &levers,
                            &mtp,
                            experts,
                            n,
                        )
                        .expect("the exact arena floor fits");
                    assert_eq!(drafted.plan.host.nvme_arena_bytes, arena);
                    assert!(drafted.plan.host.nvme_expert_bytes > 0);
                }
            }
        }

        /// A stage card with a named reserve (an integrated card's
        /// activation forms): the drafted plan's headroom is the card's usable
        /// bytes less every term the plan counts, the reserve and the draft's
        /// bytes included, for one slot and for several.
        #[test]
        fn drafted_headroom_counts_the_stage_cards_reserves() {
            let (inputs, mut machine) = (inputs(), machine());
            machine.cards[0].reserves.push((
                crate::arch::qwen35moe::place::ACT_FORMS_RESERVE.to_string(),
                64 << 20,
            ));
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            for n in [1usize, 2] {
                let drafted = inputs
                    .plan_mtp_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        &mtp,
                        Experts::Host,
                        n,
                    )
                    .expect("the drafted plan");
                let (_, reserve) = draft_of(&mtp, n as u64, drafted.store);
                let t = &drafted.plan.cards[0];
                assert_eq!(t.reserve_bytes, 64 << 20, "{n} slots");
                assert_eq!(
                    drafted.headroom_bytes,
                    i128::from(drafted.plan.usable_bytes(&machine.cards[0]))
                        - i128::from(t.bytes())
                        - i128::from(reserve),
                    "{n} slots"
                );
            }
        }

        /// [`inputs`] with the dense matrices of a delta layer (0) and of an attention layer (3)
        /// at the sizes the file gives them, layer 0's queries and gate merged when `merged`.
        fn dense(merged: bool) -> PlanInputs {
            use crate::arch::names as common;
            use crate::arch::qwen35moe::names;
            use GgmlType::{BF16, IQ3_S, IQ4_NL, IQ4_XS, Q6_K};
            let mut inputs = inputs();
            let mut add = |l: usize, name: String, ty: GgmlType, k: u64, rows: u64| {
                let role = if name.contains("shexp") {
                    Role::SharedExpert
                } else {
                    Role::Attention
                };
                inputs.model.tensors.push(ModelTensor {
                    name,
                    shard: 0,
                    layer: Some(l),
                    role,
                    ty,
                    dims: vec![k, rows],
                    file_bytes: k * rows,
                    gathered_rows: None,
                });
            };
            if merged {
                add(0, names::attn_qkv_gate(0), IQ4_XS, 2560, 10_240 + 6144);
            } else {
                add(0, names::attn_qkv(0), IQ4_XS, 2560, 10_240);
                add(0, names::attn_gate(0), IQ4_XS, 2560, 6144);
            }
            add(0, names::ssm_out(0), Q6_K, 6144, 2560);
            add(3, names::attn_q(3), IQ4_XS, 2560, 12_288);
            add(3, names::attn_k(3), IQ4_XS, 2560, 512);
            // A matrix with no planes of its own keeps the file's values.
            add(3, names::attn_v(3), BF16, 2560, 512);
            add(3, names::attn_output(3), Q6_K, 6144, 2560);
            for l in [0, 3] {
                add(l, common::ffn_gate_shexp(l), IQ3_S, 2560, 640);
                add(l, common::ffn_up_shexp(l), IQ3_S, 2560, 640);
                add(l, common::ffn_down_shexp(l), IQ4_NL, 640, 2560);
            }
            inputs
        }

        /// A long prompt's 8-bit matrices by the word that reads them: the shared expert's gate
        /// and up, or every projection beside them, a slot a role, no two matrices of one layer in
        /// one, the merged queries and gate as the two the load makes of them, and no matrix the
        /// walk reads another way. The stage card's reserve is the largest of each slot at 33 / 32 B
        /// a value, or 65 / 64 and two counters as int8, and the same form of each row width they read a position,
        /// the MXFP8 one not counted again on a card that reserves its rows' forms already; a load
        /// whose units are all short reserves nothing, and a plan of the reserve gives its bytes up.
        /// The load reads the word and the row back at that ubatch or a smaller one; a short row,
        /// two rows and a row on a load that holds none are refused by name.
        ///
        /// FAIL-first: the int8 form left out beside `ACT_FORMS_RESERVE`; `attn_k` in `attn_output`'s role puts two matrices of layer 3 in one slot;
        /// the merged gate read at the merged matrix's rows makes its slot 16,384 rows; the
        /// forms counted beside `ACT_FORMS_RESERVE` add 8,984 B a position; `fp8-shared` listing
        /// every role is `fp8`'s reserve under its name.
        #[test]
        fn long_prompts_8_bit_matrices_are_a_reserve_of_the_stage_card() {
            use super::super::{ACT_FORMS_RESERVE, PlaceError, prompt_twin_reserve};
            use bloomery_levers::PassWeights::{
                File, Fp4, Fp4Rows, Fp4Weights, Fp8, Fp8Shared, Int8,
            };
            const HIDDEN: u64 = 2560 + 80 + 4;
            const ATTN: u64 = 6144 + 192 + 4;
            let shared = [640 * 2560, 640 * 2560];
            // Beside them: qkv|q, z|out, ssm_out|k.
            let every = [
                shared[0],
                shared[1],
                12_288 * 2560,
                6144 * 2560,
                6144 * 2560,
            ];
            let bare = machine().cards[0].clone();
            assert!(inputs().prompt_twin_slots(Fp8).is_empty());
            assert_eq!(inputs().prompt_twin_bytes(&bare, 4096, Fp8), 0);
            for word in [File, Fp4, Fp4Weights, Fp4Rows] {
                assert!(dense(false).prompt_twin_slots(word).is_empty());
                assert_eq!(prompt_twin_reserve(word), None);
            }
            let words = [
                (Fp8Shared, &shared[..], HIDDEN),
                (Fp8, &every[..], HIDDEN + ATTN),
                (Int8, &every[..], (2560 + 6144) / 64 * 65),
            ];
            for (merged, (word, values, forms)) in [false, true]
                .into_iter()
                .flat_map(|m| words.map(|w| (m, w)))
            {
                let inputs = dense(merged);
                // Whole tiles of rows, so an int8 scale a 256 values is a 64th of them.
                let plane = |v: &u64| {
                    if word == Int8 {
                        v / 64 * 65
                    } else {
                        v / 32 * 33
                    }
                };
                // The int8 slots' two u32 counters stand beside them once.
                let once = if word == Int8 { 8 } else { 0 };
                let planes: u64 = values.iter().map(plane).sum::<u64>() + once;
                let slots = inputs.prompt_twin_slots(word);
                let largest: Vec<u64> = (slots.iter())
                    .map(|s| s.iter().map(|m| m.rows * m.k).max().expect("a matrix"))
                    .collect();
                assert_eq!(largest, values, "{word:?}, merged {merged}");
                for slot in &slots {
                    let mut layers: Vec<&str> = slot
                        .iter()
                        .filter_map(|m| m.name.split('.').nth(1))
                        .collect();
                    let listed = layers.len();
                    layers.dedup();
                    assert_eq!(layers.len(), listed, "two matrices of a layer: {slot:?}");
                }
                for (u, want) in [
                    (127, 0),
                    (128, planes + 128 * forms),
                    (4096, planes + 4096 * forms),
                ] {
                    let got = inputs.prompt_twin_bytes(&bare, u, word);
                    assert_eq!(got, want, "{word:?}, ubatches of {u}");
                }
                let mut unified = bare.clone();
                (unified.reserves).push((ACT_FORMS_RESERVE.to_string(), 4096 * 14_772));
                let rows = if word == Int8 { 4096 * forms } else { 0 };
                assert_eq!(
                    inputs.prompt_twin_bytes(&unified, 4096, word),
                    planes + rows
                );

                let mut wide = machine();
                let named = (Some(word), true, false);
                (inputs.settle_prompt_twins(&mut wide, 4096, named, |_| Ok(0)))
                    .expect("a load that runs it");
                let want = planes + 4096 * forms;
                let stage = wide.cards[0].clone();
                let row = |b| {
                    let name = prompt_twin_reserve(word).expect("a word with a reserve");
                    (name.to_string(), b)
                };
                assert_eq!(stage.reserves, [row(want)]);
                for u in [4096, 512] {
                    let held = inputs.prompt_twin_held(&stage, u).expect("the row");
                    assert_eq!(held, (word, want));
                }
                assert_eq!(
                    inputs.prompt_twin_held(&bare, 4096).expect("no row"),
                    (File, 0)
                );
                let levers = PlanLevers::default();
                let plan = |m| {
                    let plan = inputs.plan_with(m, (CTX, UBATCH_PLANNED), &levers, Experts::Host);
                    plan.expect("the plan").cards[0].reserve_bytes
                };
                assert_eq!(plan(&wide) - plan(&machine()), want);

                let refused = |rows: &[u64], u: u64| {
                    let mut card = bare.clone();
                    card.reserves = rows.iter().map(|&b| row(b)).collect();
                    match inputs.prompt_twin_held(&card, u) {
                        Err(PlaceError::PromptTwinReserve { got, want, .. }) => {
                            assert_eq!(got, rows);
                            want
                        }
                        other => panic!("{rows:?} at {u}: not refused: {other:?}"),
                    }
                };
                assert_eq!(refused(&[want - 1], 4096), want);
                assert_eq!(refused(&[want; 2], 4096), want);
                assert_eq!(refused(&[want], 127), 0);
            }
        }

        /// `inputs` with the hyper-connections of every layer and of the output at the sizes the file gives them, the
        /// downs, the ups and the injects BF16, a layer's down and inject one tensor when `merged`.
        fn connected(inputs: PlanInputs, merged: bool) -> PlanInputs {
            connected_over(inputs, merged, 2560)
        }

        /// [`connected`] over streams of `d` values; the card keeps the downs' and the ups' words, as
        /// `roles::classify` has it of a file's.
        fn connected_over(mut inputs: PlanInputs, merged: bool, d: u64) -> PlanInputs {
            use crate::arch::qwen35moe::names::{self, Sub};
            inputs.model.bf16_words = |t| {
                let ends = ["_down.weight", "_down_inject.weight", "_up.weight"];
                t.role == Role::HyperConnection && ends.iter().any(|end| t.name.ends_with(end))
            };
            let wide = 4 * d;
            let mut add = |layer: Option<usize>, name: String, k: u64, rows: u64| {
                inputs.model.tensors.push(ModelTensor {
                    name,
                    shard: 0,
                    layer,
                    role: Role::HyperConnection,
                    ty: GgmlType::BF16,
                    dims: vec![k, rows],
                    file_bytes: 2 * k * rows,
                    gathered_rows: None,
                });
            };
            for l in 0..inputs.model.layers {
                for sub in [Sub::Attn, Sub::Ffn] {
                    if merged {
                        add(Some(l), names::hc_down_inject(l, sub), wide, 324);
                    } else {
                        add(Some(l), names::hc_down(l, sub), wide, 320);
                        add(Some(l), names::hc_inject(l, sub), wide, 4);
                    }
                    add(Some(l), names::hc_up(l, sub), 320, wide);
                }
            }
            add(None, names::output_hc_down(), wide, 320);
            add(None, names::output_hc_up(), 320, wide);
            inputs
        }

        /// A long unit's connections under `int8`: two slots behind the dense matrices', a layer's two downs in two of
        /// them, each with its inject's rows, whether the file holds the two apart or as one; 324 rows of 10,240 at a
        /// byte a value and a scale a 256 in whole tiles of 128 rows, and no form of a unit's rows. Under the MXFP8
        /// words, and on a file where a connection's up or the output's down holds another type, none. A file of BF16
        /// matrices alone runs the word where it is named and the file's values where it is not.
        ///
        /// FAIL-first: the inject's rows left out take 320 rows of scales and values; the connections' width counted
        /// among the row widths adds 10,400 B a position; the up's type unasked lists the downs of a file with a Q8_0 up; the unset
        /// word asked only what the load lacks runs `int8` on the BF16 file.
        #[test]
        fn a_long_units_connections_take_two_slots_of_int8_planes() {
            use super::super::{PromptTwin, prompt_twin_reserve};
            use crate::arch::qwen35moe::names::{self, Sub};
            use bloomery_levers::PassWeights::{File, Fp8, Fp8Shared, Int8};
            const SLOT: u64 = 324 * 10_240 + 4 * 384 * 40;
            let card = machine().cards[0].clone();
            for merged in [false, true] {
                let (bare, with) = (dense(merged), connected(dense(merged), merged));
                for word in [Fp8, Fp8Shared, File] {
                    assert_eq!(with.prompt_twin_slots(word), bare.prompt_twin_slots(word));
                }
                let (without, slots) = (bare.prompt_twin_slots(Int8), with.prompt_twin_slots(Int8));
                let (listed, mixes) = slots.split_at(without.len());
                assert_eq!(listed, without);
                let want = [Sub::Attn, Sub::Ffn].map(|sub| {
                    let of = |l| PromptTwin {
                        name: names::hc_down(l, sub),
                        below: Some(names::hc_inject(l, sub)),
                        rows: 324,
                        k: 10_240,
                        mix: true,
                    };
                    (0..with.model.layers).map(of).collect::<Vec<_>>()
                });
                assert_eq!(mixes, want, "merged {merged}");
                for u in [128, 4096] {
                    let of = |inputs: &PlanInputs| inputs.prompt_twin_bytes(&card, u, Int8);
                    assert_eq!(of(&with) - of(&bare), 2 * SLOT, "ubatches of {u}");
                }
                assert_eq!(with.prompt_twin_bytes(&card, 127, Int8), 0);
                for name in [names::hc_up(3, Sub::Ffn), names::output_hc_down()] {
                    let mut other = connected(dense(merged), merged);
                    let at = other.model.tensors.iter_mut().find(|t| t.name == name);
                    at.expect("the tensor").ty = GgmlType::Q8_0;
                    assert_eq!(other.prompt_twin_slots(Int8), without, "{name}");
                }
            }
            let mut values = inputs();
            values.model.layers = 48;
            let values = connected(values, true);
            assert_eq!(values.prompt_twin_bytes(&card, 4096, Int8), 2 * SLOT + 8);
            for (named, want) in [(None, File), (Some(Int8), Int8)] {
                let mut machine = machine();
                let on = ((named, Int8), true, false);
                let word = values.settle_prompt_word(&mut machine, 4096, on, |_| Ok(0));
                assert_eq!(word.expect("a word the load runs"), want);
                let rows: Vec<_> = machine.cards[0].reserves.iter().collect();
                let held = (prompt_twin_reserve(want)).map(|name| (name.to_string(), 2 * SLOT + 8));
                assert_eq!(rows, held.iter().collect::<Vec<_>>());
            }
        }

        /// A connection is listed by what the card holds of it, not by its type in the file: a load that asked for its
        /// bottlenecks in Q8_0 planes ([`PlanInputs::bottlenecks_in_q8`]) lists none, whether it asked of the downs and
        /// the ups or, where a file holds a down and its inject as one, of the ups alone, and neither does a file with an
        /// inject that is no f32 on the card. The dense matrices beside them stay listed, so the load runs the word.
        ///
        /// FAIL-first: the types of the file asked in place of the card's forms list the downs of both files
        /// that asked, whose load then refuses a down with no BF16 words.
        #[test]
        fn a_connection_the_card_holds_otherwise_is_not_listed() {
            use crate::arch::qwen35moe::names::{self, Sub};
            use bloomery_levers::PassWeights::Int8;
            for (merged, asked) in [(false, 4), (true, 2)] {
                let dense_alone = dense(merged).prompt_twin_slots(Int8);
                let mut q8 = connected(dense(merged), merged);
                assert!(q8.prompt_twin_slots(Int8).len() > dense_alone.len());
                assert_eq!(q8.bottlenecks_in_q8(), asked * q8.model.layers);
                assert_eq!(
                    q8.prompt_twin_slots(Int8),
                    dense_alone,
                    "BLOOMERY_QWEN38_HC=q8_0, merged {merged}"
                );
            }
            let mut other = connected(dense(false), false);
            let inject = names::hc_inject(1, Sub::Attn);
            let at = other.model.tensors.iter_mut().find(|t| t.name == inject);
            at.expect("the tensor").ty = GgmlType::Q8_0;
            let dense_alone = dense(false).prompt_twin_slots(Int8);
            assert_eq!(other.prompt_twin_slots(Int8), dense_alone, "{inject}");
        }

        /// The streams the int8 norm takes are the ones the plan lists: whole runs of 256 values, and
        /// [`kernels::INT8_NORM_RUNS`] of them at most. A wider stream's connections, and one of no whole runs, keep the file's
        /// values from the plan on, and the dense matrices beside them stay listed.
        ///
        /// FAIL-first: the most runs left out of the rule lists the connections of 11 runs, which the first long
        /// unit's mix refuses.
        #[test]
        fn a_stream_past_the_int8_norms_most_keeps_the_files_values() {
            use crate::placement::kernels::{INT8_NORM_RUNS, INT8_RUN};
            use bloomery_levers::PassWeights::Int8;
            let most = INT8_NORM_RUNS * INT8_RUN;
            assert!(most >= 2560, "Flash-Next's streams");
            for merged in [false, true] {
                let alone = dense(merged).prompt_twin_slots(Int8).len();
                for (d, mixes) in [
                    (INT8_RUN, 2),
                    (most, 2),
                    (most + INT8_RUN, 0),
                    (most - 128, 0),
                ] {
                    let with = connected_over(dense(merged), merged, d);
                    let listed = with.prompt_twin_slots(Int8).len() - alone;
                    assert_eq!(listed, mixes, "streams of {d} values, merged {merged}");
                }
            }
        }

        /// What a load's long prompts read by `BLOOMERY_PASS_WEIGHTS`, whichever word an unset
        /// lever runs: that word and its reserve where nothing keeps the load from it, and the
        /// file's values on the machine as it was where something does, a plan with no room for it
        /// among them, which is asked of an unset word alone. `file` never touches the machine, and
        /// a word the load cannot run is refused by name. The load line's why is the reason the
        /// default had.
        ///
        /// FAIL-first: the plan asked of a named word too leaves `fp8` on `file` with no room;
        /// the reserve left behind a refused plan keeps its row; a named word held by what holds
        /// the default is refused on an integrated card; the scored model left unasked runs the
        /// default on another.
        #[test]
        fn long_prompts_read_8_bit_planes_where_the_load_can() {
            use super::super::PlaceError;
            use bloomery_levers::PassWeights::{
                self, File, Fp4, Fp4Rows, Fp4Weights, Fp8, Fp8Shared, Int8,
            };
            type On = (Option<PassWeights>, bool, bool);
            // The scored model by its layers, the same file with none such, and another model.
            let [mut low, mut none, other] = [dense(false), inputs(), dense(false)];
            for inputs in [&mut low, &mut none] {
                inputs.model.layers = 48;
            }
            let settle = |inputs: &PlanInputs, u, (named, native, integrated): On, unset, room| {
                let (mut machine, asked) = (machine(), std::cell::Cell::new(false));
                let on = ((named, unset), native, integrated);
                let word = inputs.settle_prompt_word(&mut machine, u, on, |m| {
                    asked.set(true);
                    assert_eq!(m.cards[0].reserves.len(), 1, "the plan's machine");
                    let short = PlaceError::Slots { slots: 0 };
                    if room { Ok(0) } else { Err(short) }
                });
                let rows = machine.cards[0].reserves.len();
                (word.map_err(|e| e.to_string()), rows, asked.get())
            };
            for unset in [Fp8Shared, Fp8, Int8] {
                for (inputs, u, on, room, want, asks) in [
                    (&low, 4096, (None, true, false), true, unset, true),
                    (&low, 4096, (None, true, false), false, File, true),
                    (&low, 127, (None, true, false), true, File, false),
                    (&low, 4096, (None, false, false), true, File, false),
                    (&low, 4096, (None, true, true), true, File, false),
                    (&none, 4096, (None, true, false), true, File, false),
                    (&other, 4096, (None, true, false), true, File, false),
                    (&other, 4096, (Some(Fp8), true, false), true, Fp8, false),
                    (&low, 4096, (Some(Fp8), true, false), false, Fp8, false),
                    (
                        &low,
                        4096,
                        (Some(Fp8Shared), true, true),
                        false,
                        Fp8Shared,
                        false,
                    ),
                    (&low, 4096, (Some(File), true, false), true, File, false),
                ] {
                    assert_eq!(
                        settle(inputs, u, on, unset, room),
                        (Ok(want), usize::from(want != File), asks),
                        "unset {unset:?}: {on:?} at {u}, room {room}"
                    );
                }
            }
            let unset_file = settle(&low, 4096, (None, true, false), File, true);
            assert_eq!(unset_file, (Ok(File), 0, false));
            for (inputs, u, on, said) in [
                (&low, 127, (Some(Fp8), true, false), "fp8: its prompt units"),
                (&low, 4096, (Some(Fp8Shared), false, false), "no native FP8"),
                (&none, 4096, (Some(Fp8), true, false), "no dense matrix"),
                (&low, 4096, (Some(Fp4), true, false), "fp4: the prompts"),
                (&low, 4096, (Some(Fp4Rows), true, false), "fp4-rows: "),
                (&low, 4096, (Some(Fp4Weights), true, false), "fp4-weights: "),
            ] {
                let (word, rows, _) = settle(inputs, u, on, Fp8Shared, true);
                let said_by = word.expect_err("a word the load cannot run");
                assert!(
                    said_by.contains(said) && said_by.contains(bloomery_levers::PASS_WEIGHTS),
                    "{said_by}"
                );
                assert_eq!(rows, 0);
            }
            let card = machine().cards[0].clone();
            for (inputs, u, on, why) in [
                (&low, 4096, (true, false), "no-room"),
                (&low, 127, (true, false), "short-units"),
                (&low, 4096, (false, false), "no-fp8-product"),
                (&low, 4096, (true, true), "integrated-card"),
                (&none, 4096, (true, false), "no-low-bit"),
                (&other, 4096, (true, false), "unscored-model"),
            ] {
                let want = (PassWeights::UNSET_QWEN38 != File).then_some(why);
                assert_eq!(inputs.prompt_file_why(&card, u, on), want);
            }
        }

        /// The 8-bit planes nobody asked for yield to the experts: the least card that holds every
        /// expert beside them runs them, a byte less reads the file's values with every expert still
        /// on it, and so does every card down to the one the experts fill alone. A byte under that one
        /// splits the experts without them too, and runs the planes. A named word takes its room on each, and
        /// [`prompt_twin_cost`] counts the experts that room keeps off the card under either.
        ///
        /// FAIL-first: a rule that asks only whether the machine plans runs `int8` a byte under the
        /// edge and leaves an expert on the host; one that yields to any expert reads `file` on the split card.
        #[test]
        fn an_unasked_words_planes_move_no_expert_off_a_whole_load() {
            use super::super::prompt_twin_cost;
            use bloomery_levers::PassWeights::{File, Int8};
            // The plans' file of four layers, and the same described as the scored model's 48.
            let (planned, mut scored) = (routed_few(dense(false)), dense(false));
            scored.model.layers = 48;
            let (at, levers) = ((CTX, UBATCH_PLANNED), PlanLevers::default());
            let off = |m: &Machine| {
                let plan = planned.plan_with(m, at, &levers, Experts::Card);
                plan.map(|p| p.host.experts)
            };
            let card_of = |usable: u64| {
                let mut machine = machine();
                machine.cards[0].usable_bytes = usable;
                machine
            };
            let filled = {
                let roomy = machine();
                let plan = planned.plan_with(&roomy, at, &levers, Experts::Card);
                let plan = plan.expect("the roomy plan");
                assert_eq!(plan.host.experts, 0);
                plan.cards[0].bytes()
            };
            let planes = scored.prompt_twin_bytes(&machine().cards[0], UBATCH_PLANNED, Int8);
            // What a card leaves off: with the planes' room, what a card smaller by it does.
            let left = |usable| off(&card_of(usable)).expect("a plan");
            assert_eq!((left(filled), left(filled - 1)), (0, 1));
            assert!(left(filled - planes) > 1, "{planes} B");
            for (usable, named, want) in [
                (filled + planes, None, Int8),
                (filled + planes - 1, None, File),
                (filled, None, File),
                (filled - 1, None, Int8),
                (filled + planes, Some(Int8), Int8),
                (filled + planes - 1, Some(Int8), Int8),
                (filled, Some(Int8), Int8),
                (filled - 1, Some(File), File),
            ] {
                let mut card = card_of(usable);
                let on = ((named, Int8), true, false);
                let word = scored
                    .settle_prompt_word(&mut card, UBATCH_PLANNED, on, off)
                    .expect("a word the load runs");
                let taken = if want == Int8 { planes } else { 0 };
                let with = left(usable - taken);
                let got = (
                    word,
                    off(&card).expect("a plan"),
                    prompt_twin_cost(&card, off).expect("a plan"),
                );
                let said = format!("{named:?} on {usable} B, {filled} B filled");
                assert_eq!(got, (want, with, with - left(usable)), "{said}");
            }
        }

        /// A named reserve that makes the target fit a card of `u64::MAX`
        /// bytes exactly leaves no room for the draft's reserve: the sum past
        /// the bound is refused by name, for one slot and for several, and not
        /// saturated into a plan with no headroom.
        #[test]
        fn a_draft_reserve_past_u64_is_refused_by_name() {
            let (inputs, mut machine) = (inputs(), machine());
            machine.cards[0].usable_bytes = u64::MAX;
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            for n in [1usize, 2] {
                let reserve = crate::arch::qwen35moe::place::ACT_FORMS_RESERVE.to_string();
                machine.cards[0].reserves = vec![(reserve.clone(), 0)];
                let others = inputs
                    .plan_mtp_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        &mtp,
                        Experts::Host,
                        n,
                    )
                    .expect("the plan")
                    .plan
                    .cards[0]
                    .bytes();
                machine.cards[0].reserves = vec![(reserve, u64::MAX - others)];
                assert!(
                    matches!(
                        inputs.plan_mtp_with_slots(
                            &machine,
                            (CTX, UBATCH_PLANNED.min(CTX)),
                            &levers,
                            &mtp,
                            Experts::Host,
                            n
                        ),
                        Err(PlaceError::Placement(
                            PlacementError::CardBytesPastU64 { .. }
                        ))
                    ),
                    "{n} slots"
                );
            }
        }

        /// The heads a load's passes make after it opened are the stage card's prompt term, out
        /// of the expert budget, at Qwen3.8's head (248,320 rows of 2,560 values in Q8_0's
        /// blocks) on a 2 MiB granule: 40 MiB for two or four slots, plain or drafted (every head
        /// of 1 to 8 rows, the widest pass's bound); 10 MiB for one drafted slot (its verify heads
        /// of 2 to 4 rows: the 3- and 4-row logits two granules each, the rest one shared); none
        /// for one plain slot (`plan_with`, untouched). The plan of two plain slots without them
        /// plus them is the plan: the same rows and every other term, its headroom less them.
        /// FAIL-first: the plan counted no head past the load's own.
        #[test]
        fn the_passes_heads_are_the_prompt_term() {
            const MIB: u64 = 1 << 20;
            let mut inputs = inputs();
            inputs.model.tensors.retain(|t| t.role != Role::Head);
            let mut head = head_tensor();
            head.dims = vec![2560, 248_320];
            head.file_bytes = 2560 / 32 * 34 * 248_320;
            inputs.model.tensors.push(head);
            let machine = machine();
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            let shape = (CTX, UBATCH_PLANNED.min(CTX));
            let prompt = |p: &Plan<'_>| p.cards[0].prompt_bytes;
            let plain = |n| {
                inputs
                    .plan_with_slots(&machine, shape, &levers, Experts::Host, n)
                    .expect("the plain plan")
            };
            let drafted = |n| {
                inputs
                    .plan_mtp_with_slots(&machine, shape, &levers, &mtp, Experts::Host, n)
                    .expect("the drafted plan")
            };
            // One plain slot makes no head past the load's, and its plan is `plan_with`'s.
            assert!(
                inputs
                    .pass_heads(1, false)
                    .expect("none")
                    .parts()
                    .is_empty()
            );
            let one = inputs
                .plan_with(&machine, shape, &levers, Experts::Host)
                .expect("the one-slot plan");
            assert_eq!(view(&plain(1)), view(&one), "one plain slot");
            assert_eq!(prompt(&plain(1)), 0, "one plain slot");
            assert_eq!(prompt(&drafted(1).plan), 10 * MIB, "one drafted slot");
            for n in [2, 4] {
                assert_eq!(prompt(&plain(n)), 40 * MIB, "{n} plain slots");
                assert_eq!(prompt(&drafted(n).plan), 40 * MIB, "{n} drafted slots");
            }
            // The plan of two plain slots without the heads (its slots' terms alone) plus the
            // heads is the plan: the same rows and every other term, the prompt term the heads
            // and the headroom less them.
            let terms = inputs.seq_terms(None);
            let rows = terms.plan_beside(2);
            let mut old = inputs
                .target_of(
                    &machine,
                    shape,
                    &levers,
                    Experts::Host,
                    Beside::reserve(rows).slots(2),
                    &terms.slots_of(2),
                )
                .expect("the plan without the heads");
            old.cards[0].grow_kv(rows);
            let new = plain(2);
            assert_eq!(new.cards[0].bytes() - old.cards[0].bytes(), 40 * MIB);
            old.cards[0].grow_prompt(40 * MIB);
            assert_eq!(view(&old), view(&new));
        }

        /// The graphs a drafted load captures past its reading are a term of every drafted
        /// plan, derived from the plan's own slots under the seat's rule (Qwen3.8's MTP shape:
        /// verify passes of 2 to 4 rows and five walks a slot, rounds of 4 rows a slot in passes
        /// of 8 rows and 8 slots): two drafted slots count 6 verify passes, 24 round passes,
        /// slot 1's step and 10 walks in the stage card's graphs term, the plan of no rule plus
        /// that term; one drafted slot its 3 verify passes and 5 walks; one plain slot nothing,
        /// its plan the plan of no rule byte for byte.
        ///
        /// FAIL-first: a drafted plan that counts no graph (the two-slot gate load's first
        /// prompt past its plan) is the plan of no rule.
        #[test]
        fn the_drafted_slots_graphs_are_a_term() {
            use crate::placement::graphs::{
                CaptureArm, CaptureRule, DraftCaptures, GraphNodes, graph_bytes,
            };

            let mut inputs = inputs();
            let machine = machine();
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            let shape = (CTX, UBATCH_PLANNED.min(CTX));
            let rule = CaptureRule {
                drafted: CaptureArm {
                    draft: Some(DraftCaptures {
                        verify_rows: 4,
                        walks: 5,
                    }),
                    rows: 4,
                    one_pass: true,
                },
                undrafted: CaptureArm {
                    draft: None,
                    rows: 1,
                    one_pass: true,
                },
                limits: (8, 8),
            };
            let nodes = GraphNodes {
                pass: super::super::PASS_LAYER_NODES * LAYERS as u64,
                walk: super::super::WALK_NODES,
            };
            let granule = machine.cards[0].granule_bytes.get();
            let bytes = |passes: u64, walks: u64| {
                (passes * graph_bytes(nodes.pass) + graph_bytes(walks * nodes.walk))
                    .next_multiple_of(granule)
            };
            let drafted = |i: &PlanInputs, n| {
                let p = i
                    .plan_mtp_with_slots(&machine, shape, &levers, &mtp, Experts::Host, n)
                    .expect("the drafted plan");
                (view(&p.plan), p.plan.cards[0].clone())
            };
            let plain = |i: &PlanInputs| {
                let p = i
                    .plan_with_slots(&machine, shape, &levers, Experts::Host, 1)
                    .expect("the plain plan");
                view(&p)
            };
            let (none_two, none_one, none_plain) =
                (drafted(&inputs, 2).1, drafted(&inputs, 1).1, plain(&inputs));
            assert_eq!(none_two.graph_bytes, 0, "no rule, no term");
            inputs.captures = Some(rule);
            let (_, two) = drafted(&inputs, 2);
            assert_eq!(two.graph_bytes, bytes(6 + 24 + 1, 10), "two drafted slots");
            let mut want = none_two;
            want.grow_graphs(two.graph_bytes);
            assert_eq!(
                format!("{two:?}"),
                format!("{want:?}"),
                "the plan of no rule plus the term"
            );
            let (_, one) = drafted(&inputs, 1);
            assert_eq!(one.graph_bytes, bytes(3, 5), "one drafted slot");
            assert_eq!(one.bytes() - none_one.bytes(), one.graph_bytes);
            assert_eq!(plain(&inputs), none_plain, "one plain slot");
        }

        /// The stage card's headroom past the bytes a plan of several slots
        /// adds to its kv class after the totals (the bytes beside every
        /// slot's stores) is the card's usable bytes less every term: on the
        /// plain plan, the drafted plan on one card, and the drafted plan
        /// (b′) whose `MtpPlan::headroom_bytes` is that card's.
        #[test]
        fn slot_plans_keep_the_headroom_usable_less_every_term() {
            let (inputs, machine) = (inputs(), machine());
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            let tiered = routed(self::inputs());
            let batch = tier_batch_of(2560, 10, 4096);
            for n in [2, 4] {
                let plain = inputs
                    .plan_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        Experts::Host,
                        n,
                    )
                    .expect("the plan");
                let (got, want) = headroom(&plain);
                assert_eq!(got, want, "{n} slots: the plain plan");
                let drafted = inputs
                    .plan_mtp_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        &mtp,
                        Experts::Host,
                        n,
                    )
                    .expect("the drafted plan");
                let (got, want) = headroom(&drafted.plan);
                assert_eq!(got, want, "{n} slots: the drafted plan on one card");
                let reserve = mtp.card_bytes_of(CTX, n).expect("the draft's card bytes");
                let bp = machine_bp(
                    crate::arch::qwen35moe::place::Stack::q8_blocks32(LAYERS),
                    4096,
                    Some(reserve),
                    batch,
                );
                let drafted = tiered
                    .plan_mtp_with_slots(
                        &bp,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        &mtp,
                        Experts::Card,
                        n,
                    )
                    .expect("the drafted plan (b′)");
                assert!(
                    drafted.plan.tier_n_l[0].iter().sum::<u64>() > 0
                        && drafted.plan.host.experts > 0,
                    "{n} slots: the tier card and the host both hold experts"
                );
                let (got, want) = headroom(&drafted.plan);
                assert_eq!(
                    (got, drafted.headroom_bytes),
                    (want, want),
                    "{n} slots: the drafted plan (b′)"
                );
            }
        }

        /// On one pool of 64 GiB, which the card's free reading and the
        /// host's figure both read, the card rule's plan of one and of two
        /// slots under the card's whole bytes leaves the host's room under
        /// the NVMe tier's floor and is refused by name; with no budget given,
        /// the card budget is lowered until the floor holds: the card keeps
        /// experts, the rest page through the tier, and the budget is marked
        /// as the pool's. The all-host rule, under its floor on a room of
        /// 32 GiB, keeps the floor's refusal: a lower card budget does not
        /// move its floor, so it is planned once.
        #[test]
        fn a_unified_pool_lowers_the_card_rules_budget_to_the_tiers_floor() {
            let pool: u64 = 64 << 30;
            let mut machine = machine();
            machine.cards[0].free_bytes = Some(pool);
            *machine.host_mut() = Host {
                usable_bytes: pool,
                reserves: vec![("pinned".to_string(), 1 << 30)],
            };
            *machine.unified_mut() = Some(UnifiedPool { bytes: pool });
            let mut inputs = routed(inputs());
            inputs.room = (pool, HostRead::Given);
            let whole = PlanLevers {
                card_budget_bytes: Some(u64::MAX).into(),
                ..PlanLevers::default()
            };
            for n in [1, 2] {
                match inputs.plan_with_slots(
                    &machine,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &whole,
                    Experts::Card,
                    n,
                ) {
                    Err(PlaceError::Placement(PlacementError::HostRoomFloor {
                        room,
                        floor,
                        ..
                    })) => assert!(floor > room, "{n} slot(s): {floor} B over {room} B"),
                    other => panic!("{n} slot(s): not the floor's refusal: {:?}", other.err()),
                }
                let plan = inputs
                    .plan_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &PlanLevers::default(),
                        Experts::Card,
                        n,
                    )
                    .unwrap_or_else(|e| panic!("{n} slot(s): {e}"));
                let budget = plan.card_budget.every().expect("a card budget");
                assert!(
                    plan.budget_from_pool && budget < pool,
                    "{n} slot(s): the pool's budget, {budget} B"
                );
                assert!(
                    plan.host.nvme_expert_bytes > 0 && plan.n_l.iter().any(|&l| l > 0),
                    "{n} slot(s): card experts and paged experts"
                );
            }
            inputs.room = (32 << 30, HostRead::Given);
            match inputs.plan_with_slots(
                &machine,
                (CTX, UBATCH_PLANNED.min(CTX)),
                &PlanLevers::default(),
                Experts::Host,
                1,
            ) {
                Err(PlaceError::Placement(PlacementError::HostRoomFloor {
                    room, floor, ..
                })) => {
                    assert!(floor > room, "the all-host rule: {floor} B over {room} B")
                }
                other => panic!(
                    "the all-host rule: not the floor's refusal: {:?}",
                    other.err()
                ),
            }
        }

        #[test]
        fn nvme_room_is_capped_by_the_unified_pool() {
            let levers = PlanLevers {
                card_budget_bytes: bloomery_levers::CardBudget::Every(1 << 30),
                ..PlanLevers::default()
            };
            let mut inputs = routed(inputs());
            for slots in [1, 2, 4] {
                let mut machine = machine();
                let ample = 1 << 40;
                machine.host_mut().usable_bytes = ample;
                *machine.unified_mut() = Some(UnifiedPool { bytes: ample });
                inputs.room = (ample, HostRead::Given);
                let whole = inputs
                    .plan_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        Experts::Card,
                        slots,
                    )
                    .unwrap();
                let pool = placement::workstation::HostNeed::of(&whole, 0).bytes() - 1;
                machine.cards[0].free_bytes = Some(pool);
                machine.host_mut().usable_bytes = pool;
                *machine.unified_mut() = Some(UnifiedPool { bytes: pool });
                inputs.room = (pool, HostRead::Given);
                let expected = inputs
                    .plan_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        Experts::Card,
                        slots,
                    )
                    .expect("the pool fits with NVMe");
                let expected_rows = format!("{:?}", expected.rows);
                let expected_counts = expected.n_l.clone();
                let expected_headroom = expected.host.headroom_bytes;
                inputs.room = (ample, HostRead::Given);
                let plan = inputs
                    .plan_with_slots(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        Experts::Card,
                        slots,
                    )
                    .expect("a larger host reading keeps the same pool budget");
                assert!(plan.host.nvme_expert_bytes > 0);
                assert_eq!(plan.n_l, expected_counts);
                assert_eq!(format!("{:?}", plan.rows), expected_rows);
                assert_eq!(plan.host.headroom_bytes, expected_headroom);
            }
        }

        #[test]
        fn node_nvme_room_is_capped_by_the_unified_pool() {
            let levers = PlanLevers {
                card_budget_bytes: bloomery_levers::CardBudget::Every(1 << 30),
                ..PlanLevers::default()
            };
            let mut inputs = routed(inputs());
            for ranks in [1, 2, 4] {
                let owned = vec![inputs.model.experts / ranks; ranks as usize];
                let ample = 1 << 40;
                let mut m = machine();
                m.host_mut().usable_bytes = ample;
                *m.unified_mut() = Some(UnifiedPool { bytes: ample });
                for rank in 1..ranks {
                    let mut tier = m.cards[0].clone();
                    tier.name = format!("tier-{rank}");
                    tier.head = false;
                    tier.layers = 0..0;
                    m.tiers.push(tier);
                    m.nodes.push(m.nodes[0].clone());
                }
                inputs.room = (ample, HostRead::Given);
                let whole = inputs
                    .plan_nodes(&m, (CTX, UBATCH_PLANNED.min(CTX)), &levers, &owned)
                    .unwrap();
                let pool = placement::workstation::HostNeed::of(&whole, 0).bytes() - 1;
                m.cards[0].free_bytes = Some(pool);
                m.host_mut().usable_bytes = pool;
                *m.unified_mut() = Some(UnifiedPool { bytes: pool });
                inputs.room = (pool, HostRead::Given);
                let expected = inputs
                    .plan_nodes(&m, (CTX, UBATCH_PLANNED.min(CTX)), &levers, &owned)
                    .expect("the node-owned experts fit with NVMe");
                let expected_rows = format!("{:?}", expected.rows);
                inputs.room = (ample, HostRead::Given);
                let plan = inputs
                    .plan_nodes(&m, (CTX, UBATCH_PLANNED.min(CTX)), &levers, &owned)
                    .expect("each rank keeps the same local pool budget");
                assert!(plan.host.nvme_expert_bytes > 0, "{ranks} ranks");
                assert_eq!(plan.tier_n_l.len(), ranks as usize - 1);
                assert_eq!(format!("{:?}", plan.rows), expected_rows);
            }
        }

        #[test]
        fn node_assignments_precede_resident_and_shared_room_checks() {
            let mut inputs = routed(inputs());
            inputs.model.tensors.push(ModelTensor {
                name: "blk.1.ple.table.weight".into(),
                shard: 0,
                layer: Some(1),
                role: Role::EngramTable,
                ty: GgmlType::F32,
                dims: vec![256, 1 << 30],
                file_bytes: 1 << 40,
                gathered_rows: Some(3),
            });
            let mut machine = machine();
            let mut tier = machine.cards[0].clone();
            tier.name = "remote".into();
            tier.head = false;
            tier.layers = 0..0;
            tier.scratch_bytes = 1 << 40;
            machine.tiers.push(tier);
            let pool = 64 << 30;
            machine.cards[0].usable_bytes = pool;
            machine.cards[0].free_bytes = Some(pool);
            machine.nodes[0].unified = Some(UnifiedPool { bytes: pool });
            inputs.room = (pool, HostRead::Given);
            let mut roomy = machine.clone();
            roomy.cards[0].usable_bytes = 1 << 40;
            roomy.cards[0].free_bytes = None;
            roomy.nodes[0].unified = None;
            let plan = inputs
                .plan_nodes(
                    &roomy,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &PlanLevers::default(),
                    &[256, 256],
                )
                .unwrap();
            assert_eq!(plan.n_l, vec![256; LAYERS]);
            assert_eq!(plan.tier_n_l, vec![vec![256; LAYERS]]);
            // PIN(2026-10-30): 64 MiB -> 32 MiB. The delta layers' one lane and record put the
            // floor at 25,661,116 B, and 64 MiB now holds an expert on layer 0 ([1, 0, 0, 0]);
            // 32 MiB is past the floor and short of an expert, as 64 MiB was.
            for budget in [None, Some(32 << 20), Some(u64::MAX)] {
                let levers = PlanLevers {
                    card_budget_bytes: budget.into(),
                    ..PlanLevers::default()
                };
                for owned in [[0, 512], [256, 256], [511, 1]] {
                    let result = inputs.plan_nodes(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &levers,
                        &owned,
                    );
                    if budget == Some(u64::MAX) && owned[0] == 511 {
                        assert!(matches!(
                            result,
                            Err(PlaceError::Placement(PlacementError::HostRoomFloor { .. }))
                        ));
                        continue;
                    }
                    let plan = result.unwrap_or_else(|e| panic!("{budget:?}, {owned:?}: {e}"));
                    assert!(plan.violations().is_empty());
                    assert_eq!(plan.row_tier().unwrap(), Some(placement::Device::Nvme));
                    assert_eq!(
                        plan.host.row_reserve_bytes,
                        placement::row_room(
                            &inputs.model,
                            UBATCH_PLANNED,
                            os::page_bytes().expect("the base page reads"),
                            inputs.row_source,
                        )
                        .unwrap()
                    );
                    assert_eq!(plan.tier_n_l, vec![vec![owned[1]; LAYERS]]);
                    assert!(plan.n_l.iter().all(|&n| n <= owned[0]));
                    if budget == Some(32 << 20) {
                        assert_eq!(plan.n_l, vec![0; LAYERS]);
                    }
                    assert_eq!(plan.cards[1].kv_bytes, 0);
                    assert_eq!(plan.cards[1].expert_bytes, 0);
                    let stage = &plan.cards[0];
                    let need = stage.dense_bytes
                        + stage.expert_bytes
                        + stage.rounding_bytes
                        + stage.kv_bytes
                        + stage.stage_rows_bytes
                        + stage.scratch_bytes
                        + stage.context_bytes
                        + stage.reserve_bytes;
                    assert_eq!(plan.pool_need().unwrap().cards, need);
                    assert_eq!(plan.host.pool_card_bytes, need);
                }
            }
            assert!(
                inputs
                    .plan_nodes(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &PlanLevers {
                            card_budget_bytes: Some(0).into(),
                            ..PlanLevers::default()
                        },
                        &[256, 256],
                    )
                    .is_err()
            );
            let levers = PlanLevers::default();
            for owned in [&[512, 0][..], &[256, 257], &[512], &[u64::MAX, 513]] {
                assert!(
                    inputs
                        .plan_nodes(&machine, (CTX, UBATCH_PLANNED.min(CTX)), &levers, owned)
                        .is_err()
                );
            }
            for ctx in [0, super::super::KERNEL_POSITIONS + 1] {
                assert!(matches!(
                    inputs.plan_nodes(
                        &machine,
                        (ctx, UBATCH_PLANNED.min(ctx)),
                        &levers,
                        &[256, 256]
                    ),
                    Err(PlaceError::Positions { .. })
                ));
            }
            machine.tiers[0].head = true;
            assert!(matches!(
                inputs.plan_nodes(
                    &machine,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &levers,
                    &[256, 256]
                ),
                Err(PlaceError::Placement(PlacementError::Tier { .. }))
            ));
            machine.tiers[0].head = false;
            machine.tiers[0].name = machine.cards[0].name.clone();
            assert!(matches!(
                inputs.plan_nodes(
                    &machine,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &levers,
                    &[256, 256]
                ),
                Err(PlaceError::Placement(PlacementError::DeviceTwice { .. }))
            ));
            machine.tiers[0].name = "remote".into();
            inputs.room = (1, HostRead::Given);
            assert!(matches!(
                inputs.plan_nodes(
                    &machine,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &PlanLevers {
                        card_budget_bytes: Some(u64::MAX).into(),
                        ..PlanLevers::default()
                    },
                    &[0, 512],
                ),
                Err(PlaceError::Placement(PlacementError::HostRoomFloor { .. }))
            ));
        }

        /// The target's `token_embd` and `output`, which an MTP draft file
        /// borrows, pass as the kernel table's embedding and head types read them,
        /// `output` as Q6_K (the UD-Q3_K_XL file's) and Q5_K (ISTA-DASLab's
        /// Qwen4-35B-A3B-GSQ-RCO-IQ2_S and -Q3_K_XXS) among them; the first absent
        /// or of another format is named.
        // PIN(2026-10-06): `output` widened to `mtp::head_kind`'s set (Q8_0
        // or Q6_K, one owner `mtp::output_form`) so the UD-Q3_K_XL target
        // lends its Q6_K head to the draft; `token_embd` stays Q8_0 alone —
        // the old test refused a Q6_K `output` by name.
        // PIN(2026-10-20): `token_embd` and `output` also pass as BF16, the
        // words the bf16 embedding rows and head gemvs read.
        // PIN(2026-12-31): `output` passes as every type `kernels::head` reads.
        // derivation: the draft's walk runs a head of a type with no launch of its
        // own through `site::kgemv`, the dense matmul the target's own head of that
        // type is (`BorrowedHead::Site`), so the refused example is F16, which the
        // head table has no entry for, where it was Q4_K, which it has.
        #[test]
        fn mtp_borrows_name_a_matrix_the_head_does_not_read() {
            let matrix = |name: &str, ty: GgmlType| ModelTensor {
                name: name.to_string(),
                shard: 0,
                layer: None,
                role: Role::Head,
                ty,
                dims: vec![2560, 248_320],
                file_bytes: 0,
                gathered_rows: None,
            };
            let with = |embd: Option<GgmlType>, out: Option<GgmlType>| {
                let mut i = inputs();
                i.model.tensors.retain(|t| t.role != Role::Head);
                i.model.tensors.extend(
                    [("token_embd.weight", embd), ("output.weight", out)]
                        .into_iter()
                        .filter_map(|(n, ty)| ty.map(|ty| matrix(n, ty))),
                );
                i.mtp_borrows()
            };
            for out in [
                GgmlType::Q8_0,
                GgmlType::Q6_K,
                GgmlType::BF16,
                GgmlType::Q5_K,
                GgmlType::Q4_K,
                GgmlType::NVFP4,
            ] {
                for embd in [GgmlType::Q8_0, GgmlType::BF16, GgmlType::IQ4_NL] {
                    assert!(with(Some(embd), Some(out)).is_ok(), "{embd} {out}");
                }
            }
            // PIN(2026-12-04): `token_embd` accepts every `kernels::embed` type
            // (including IQ4_NL and K-quants); F32 has no embed entry and is refused.
            for (embd, out, name, ty) in [
                (
                    Some(GgmlType::Q8_0),
                    Some(GgmlType::F16),
                    "output.weight",
                    Some(GgmlType::F16),
                ),
                (
                    Some(GgmlType::F32),
                    Some(GgmlType::Q8_0),
                    "token_embd.weight",
                    Some(GgmlType::F32),
                ),
                (Some(GgmlType::Q8_0), None, "output.weight", None),
            ] {
                match with(embd, out) {
                    Err(PlaceError::DraftBorrow { name: n, ty: t }) => {
                        assert_eq!((n.as_str(), t), (name, ty));
                    }
                    other => panic!("{embd:?} {out:?}: {other:?}"),
                }
            }
            // The refusal's list is the table's, not a copy of it.
            match with(Some(GgmlType::Q8_0), Some(GgmlType::F16)) {
                Err(e) => {
                    let e = e.to_string();
                    let (what, types) = e.split_once(" and its output as ").expect("the list");
                    assert_eq!(
                        what,
                        "the target's output.weight is f16; the MTP draft reads the target's \
                         token_embd as Q8_0 or BF16"
                    );
                    for ty in ["q8_0", "q4_K", "q5_K", "q6_K", "bf16", "nvfp4"] {
                        assert!(types.split([',', ' ']).any(|w| w == ty), "{ty}: {types}");
                    }
                }
                Ok(()) => panic!("an F16 output passed"),
            }
        }

        /// The draft's inputs, its store walk's rows named (`Some`) or left to the plan.
        fn mtp_of(rows: Option<StoreRows>) -> MtpInputs {
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            match rows {
                Some(rows) => mtp.asking(rows),
                None => mtp,
            }
        }

        /// A one-card drafted plan of the synthetic file's routed stacks at `usable` card
        /// bytes under the card expert rule, its draft's rows named (`Some`) or left to the
        /// plan (`None`); `None` when the plan is refused.
        fn store_plan(
            inputs: &PlanInputs,
            usable: u64,
            rows: Option<StoreRows>,
        ) -> Option<((u64, u64), StoreRows, StoreWhy)> {
            let mut machine = machine();
            machine.cards[0].usable_bytes = usable;
            let mtp = mtp_of(rows);
            let plan = inputs
                .plan_mtp_with(
                    &machine,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &PlanLevers::default(),
                    &mtp,
                    Experts::Card,
                )
                .ok()?;
            let total = usable - u64::try_from(plan.headroom_bytes).ok()?;
            Some((
                (plan.plan.cards[0].experts, total),
                plan.store,
                plan.store_why,
            ))
        }

        /// `inputs` with 16 routed Q4_K experts on every layer (35,389,440 B each, 2.2 GB in
        /// all): a card holds them whole, or some on the host.
        fn routed_few(mut inputs: PlanInputs) -> PlanInputs {
            for l in 0..LAYERS {
                inputs.model.tensors.push(ModelTensor {
                    name: format!("blk.{l}.ffn_gate_exps.weight"),
                    shard: 0,
                    layer: Some(l),
                    role: Role::RoutedExperts,
                    ty: GgmlType::Q4_K,
                    dims: vec![2560, 24_576, 16],
                    file_bytes: 16 * 24_576 * 10 * 144,
                    gathered_rows: None,
                });
            }
            inputs.model.experts = 16;
            inputs
        }

        /// The card sizes, a MiB apart, from three experts below the card that holds every
        /// expert and the smaller arena, to an expert past the card that also holds the larger
        /// one: where the larger arena fits beside every expert, costs some, or the smaller
        /// arena already costs some.
        fn store_sizes(inputs: &PlanInputs) -> impl Iterator<Item = u64> {
            let expert = 35_389_440u64;
            let (whole, _, _) =
                store_plan(inputs, 1 << 40, Some(StoreRows::Least)).expect("the roomy plan");
            let extra = mtp_of(None).arena_bytes_at(StoreRows::Most)
                - mtp_of(None).arena_bytes_at(StoreRows::Least);
            let total = whole.1;
            let (from, to) = (total - 3 * expert, total + extra + expert);
            (0..=(to - from) >> 20).map(move |mib| from + (mib << 20))
        }

        /// A room that holds the larger arena beside the same card experts: the plan takes 512
        /// rows, `Room`, and its card experts are the 64-row plan's.
        #[test]
        fn the_store_walk_takes_512_rows_where_the_room_holds_them() {
            let inputs = routed_few(inputs());
            let mut fits = 0;
            for usable in store_sizes(&inputs) {
                let Some((experts, rows, why)) = store_plan(&inputs, usable, None) else {
                    continue;
                };
                let (least, ..) = store_plan(&inputs, usable, Some(StoreRows::Least))
                    .expect("the smaller arena's plan");
                if why == StoreWhy::Room {
                    fits += 1;
                    assert_eq!(rows, StoreRows::Most, "{usable} B");
                    assert_eq!(experts.0, least.0, "{usable} B: no card expert displaced");
                }
            }
            assert!(fits > 0, "no card size in the sweep leaves the room");
        }

        /// A room where the larger arena would displace a card expert: the plan keeps 64
        /// rows, `Displaces` naming the experts it would cost, and the plan with the larger arena
        /// asked for holds exactly that many fewer.
        #[test]
        fn the_store_walk_keeps_64_rows_where_512_displace_an_expert() {
            let inputs = routed_few(inputs());
            let mut displaced = 0;
            for usable in store_sizes(&inputs) {
                let Some((experts, rows, why)) = store_plan(&inputs, usable, None) else {
                    continue;
                };
                if let StoreWhy::Displaces { experts: cost } = why {
                    displaced += 1;
                    assert_eq!(rows, StoreRows::Least, "{usable} B");
                    assert!(cost > 0, "{usable} B");
                    let (most, ..) = store_plan(&inputs, usable, Some(StoreRows::Most))
                        .expect("the larger arena's plan");
                    assert_eq!(experts.0 - most.0, cost, "{usable} B");
                }
            }
            assert!(
                displaced > 0,
                "no card size in the sweep displaces an expert"
            );
        }

        /// A card that holds the smaller arena and not the larger one, with no card expert to
        /// displace (the host rule): the plan keeps 64 rows, `Short`; one byte more takes 512,
        /// `Room`. Named rows are the plan's whatever the room (`Asked`).
        #[test]
        fn the_store_walk_is_short_by_the_cards_bound() {
            let inputs = inputs();
            let extra = mtp_of(None).arena_bytes_at(StoreRows::Most)
                - mtp_of(None).arena_bytes_at(StoreRows::Least);
            let plan = |usable: u64, rows: Option<StoreRows>| {
                let mut machine = machine();
                machine.cards[0].usable_bytes = usable;
                let mtp = mtp_of(rows);
                inputs
                    .plan_mtp_with(
                        &machine,
                        (CTX, UBATCH_PLANNED.min(CTX)),
                        &PlanLevers::default(),
                        &mtp,
                        Experts::Host,
                    )
                    .map(|p| (p.store, p.store_why, p.headroom_bytes))
            };
            let (rows, why, _) = plan(1 << 40, None).expect("the roomy plan");
            assert_eq!((rows, why), (StoreRows::Most, StoreWhy::Room));
            let (.., headroom) = plan(1 << 40, Some(StoreRows::Least)).expect("the least plan");
            let total = (1u64 << 40) - u64::try_from(headroom).expect("headroom");
            let (rows, why, _) = plan(total + extra - 1, None).expect("the tight plan");
            assert_eq!((rows, why), (StoreRows::Least, StoreWhy::Short));
            let (rows, why, _) = plan(total + extra, None).expect("the fitting plan");
            assert_eq!((rows, why), (StoreRows::Most, StoreWhy::Room));
            assert!(
                plan(total + extra - 1, Some(StoreRows::Most)).is_err(),
                "the named larger arena past the card is refused"
            );
            let (rows, why, _) = plan(1 << 40, Some(StoreRows::Least)).expect("asked");
            assert_eq!((rows, why), (StoreRows::Least, StoreWhy::Asked));
        }

        #[test]
        fn bp_reserves_the_drafts_slots() {
            let inputs = inputs();
            let mtp =
                MtpInputs::from_parts(draft(HeadSet::Full), &file()).expect("the draft's inputs");
            let levers = PlanLevers::default();
            let batch = tier_batch_of(2560, 10, 4096);
            for n in [1, 2, 4] {
                let reserve = mtp.card_bytes_of(CTX, n).expect("the draft's card bytes");
                let machine = machine_bp(
                    crate::arch::qwen35moe::place::Stack::q8_blocks32(LAYERS),
                    4096,
                    Some(reserve),
                    batch,
                );
                let r = inputs.plan_mtp_with_slots(
                    &machine,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &levers,
                    &mtp,
                    Experts::Card,
                    n,
                );
                assert!(
                    !matches!(r, Err(PlaceError::DraftReserve { .. })),
                    "{n} slots: {:?}",
                    r.err()
                );
                // The stage card's reserve row names the arena: the smaller one.
                if let Ok(plan) = r {
                    assert_eq!(
                        (plan.store, plan.store_why),
                        (StoreRows::Least, StoreWhy::Reserve),
                        "{n} slots"
                    );
                }
            }
            let one = mtp.card_bytes(CTX).expect("one sequence's card bytes");
            let two = mtp
                .card_bytes_of(CTX, 2)
                .expect("two sequences' card bytes");
            assert!(two > one, "{two} B for two sequences, {one} B for one");
            let machine = machine_bp(
                crate::arch::qwen35moe::place::Stack::q8_blocks32(LAYERS),
                4096,
                Some(one),
                batch,
            );
            match inputs.plan_mtp_with_slots(
                &machine,
                (CTX, UBATCH_PLANNED.min(CTX)),
                &levers,
                &mtp,
                Experts::Card,
                2,
            ) {
                Err(PlaceError::DraftReserve { got, want, .. }) => {
                    assert_eq!((got, want), (vec![one], Some(two)));
                }
                other => panic!("want the draft reserve refused: {:?}", other.err()),
            }
        }

        /// The card route's run over the synthetic file's routed stacks
        /// ([`routed`]: 35,389,440 B an expert): on a card that holds every
        /// expert the plan widens it to a ubatch of 4,096 positions,
        /// reserving 2,048 run tokens more of 170,360 B, which a load reads
        /// back as its run and arena bytes; on a 40 GiB card the experts
        /// fill, that reserve would take experts, so the card keeps runs of
        /// 2,048 tokens, as do a host-routed plan and a ubatch of one run. On
        /// one pool the card's reserves take the host's room too: at the
        /// least room that keeps a 1 GiB PLE table on the host with every
        /// expert on the card, the reserve would page the table from the
        /// NVMe tier, so the card keeps its runs; a run's bytes more room
        /// widens it. A load refuses by name a reserve of other bytes (a
        /// tiered load's run holds 2,048 · (170,360 − 102,440) B more, the
        /// join keeping the down rows and places), two of them, or one beside
        /// a ubatch of one run, even of 0 B. In the native form the reserve
        /// is 2,048 run tokens of 108,172 B (a tiered load's 108,172 −
        /// 102,440), which a load reads back in that form and refuses in the
        /// other. What the caller reads of a plan is read of the plan of the
        /// machine returned, widened or not.
        #[test]
        fn the_card_route_runs_the_whole_ubatch_where_nothing_moves_for_it() {
            let inputs = routed(inputs());
            let levers = PlanLevers::default();
            assert!(matches!(
                widen_card_route(machine(), 4096, RouteForm::Rows, |_, _| Ok(()), |_| ()),
                Err(super::super::PlaceError::MissingPlan)
            ));
            let calls = std::cell::Cell::new(0);
            assert!(matches!(
                widen_card_route(
                    machine(),
                    4096,
                    RouteForm::Rows,
                    |m, on| {
                        calls.set(calls.get() + 1);
                        if calls.get() == 1 {
                            inputs
                                .plan_with(m, (CTX, UBATCH_PLANNED), &levers, Experts::Card)
                                .map(|p| on(&p))
                        } else {
                            Ok(())
                        }
                    },
                    |_| ()
                ),
                Err(super::super::PlaceError::MissingPlan)
            ));
            for (ctx, ubatch) in [(CTX, 0), (CTX, 4097), (8, 9)] {
                assert!(matches!(
                    inputs.plan_with(&machine(), (ctx, ubatch), &levers, Experts::Card),
                    Err(super::super::PlaceError::Ubatch { .. })
                ));
            }
            let widen_in = |inputs: &PlanInputs,
                            machine: Machine,
                            ub: u64,
                            experts: Experts,
                            form: RouteForm| {
                let (machine, read) = widen_card_route(
                    machine,
                    ub,
                    form,
                    |m, on| {
                        inputs
                            .plan_with(m, (CTX, UBATCH_PLANNED.min(CTX)), &levers, experts)
                            .map(|p| on(&p))
                    },
                    |p| p.cards[0].reserve_bytes,
                )
                .expect("the plan");
                let returned = inputs
                    .plan_with(&machine, (CTX, UBATCH_PLANNED.min(CTX)), &levers, experts)
                    .expect("the plan")
                    .cards[0]
                    .reserve_bytes;
                assert_eq!(read, returned, "the read is of the machine returned");
                machine
            };
            let widen_by = |inputs: &PlanInputs, machine: Machine, ub: u64, experts: Experts| {
                widen_in(inputs, machine, ub, experts, RouteForm::Rows)
            };
            let widen = |machine: Machine, ub: u64, experts: Experts| {
                widen_by(&inputs, machine, ub, experts)
            };
            let unit = route_unit_bytes(4096, false, RouteForm::Rows);
            assert_eq!(
                (unit, route_unit_bytes(4096, true, RouteForm::Rows)),
                (78_659_584, 1_327_104)
            );
            let native = route_unit_bytes(4096, false, RouteForm::Native);
            assert_eq!(
                (native, route_unit_bytes(4096, true, RouteForm::Native)),
                (1_409_024, 1_327_104)
            );
            let whole_native = widen_in(&inputs, machine(), 4096, Experts::Card, RouteForm::Native);
            assert_eq!(
                whole_native.cards[0].reserves,
                vec![(ROUTE_UNIT_RESERVE.to_string(), native)]
            );
            assert_eq!(
                card_route_run(&whole_native.cards[0], 4096, false, RouteForm::Native)
                    .expect("the native run"),
                (4096, native)
            );
            let whole = widen(machine(), 4096, Experts::Card);
            assert_eq!(
                whole.cards[0].reserves,
                vec![(ROUTE_UNIT_RESERVE.to_string(), unit)]
            );
            let plan = inputs
                .plan_with(
                    &whole,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &levers,
                    Experts::Card,
                )
                .expect("the widened plan");
            assert_eq!(plan.n_l, vec![512; LAYERS]);
            assert_eq!(
                card_route_run(&whole.cards[0], 4096, false, RouteForm::Rows).expect("the run"),
                (4096, unit)
            );
            let mut filled = machine();
            filled.cards[0].usable_bytes = 40 << 30;
            let n_l = inputs
                .plan_with(
                    &filled,
                    (CTX, UBATCH_PLANNED.min(CTX)),
                    &levers,
                    Experts::Card,
                )
                .expect("the plan")
                .n_l;
            assert!(n_l.iter().all(|&n| 0 < n && n < 512), "{n_l:?}");
            for (m, ub, experts) in [
                (filled, 4096, Experts::Card),
                (machine(), 4096, Experts::Host),
                (machine(), 2048, Experts::Card),
            ] {
                let kept = widen(m, ub, experts);
                assert!(kept.cards[0].reserves.is_empty(), "{ub} {experts:?}");
                assert_eq!(
                    card_route_run(&kept.cards[0], ub, false, RouteForm::Rows).expect("the run"),
                    (2048, 0)
                );
            }
            let mut tabled = routed(self::inputs());
            tabled.model.tensors.push(ModelTensor {
                name: "blk.1.ple.table.weight".into(),
                shard: 0,
                layer: Some(1),
                role: Role::EngramTable,
                ty: GgmlType::F32,
                dims: vec![256, 1 << 20],
                file_bytes: 1 << 30,
                gathered_rows: Some(3),
            });
            let pool: u64 = 1 << 40;
            let mut pooled = machine();
            pooled.cards[0].free_bytes = Some(pool);
            *pooled.host_mut() = Host {
                usable_bytes: pool,
                reserves: Vec::new(),
            };
            *pooled.unified_mut() = Some(UnifiedPool { bytes: pool });
            let table_on_host = |inputs: &PlanInputs, m: &Machine| {
                inputs
                    .plan_with(m, (CTX, UBATCH_PLANNED.min(CTX)), &levers, Experts::Card)
                    .is_ok_and(|p| {
                        p.n_l == vec![512; LAYERS]
                            && p.row_tier().ok() == Some(Some(placement::Device::Host))
                    })
            };
            let (mut lo, mut hi) = (0, pool);
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                tabled.room = (mid, HostRead::Given);
                if table_on_host(&tabled, &pooled) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            tabled.room = (hi, HostRead::Given);
            assert!(table_on_host(&tabled, &pooled), "the least room: {hi} B");
            let kept = widen_by(&tabled, pooled.clone(), 4096, Experts::Card);
            assert!(kept.cards[0].reserves.is_empty(), "{hi} B of room");
            tabled.room = (hi + unit, HostRead::Given);
            let wide = widen_by(&tabled, pooled, 4096, Experts::Card);
            assert_eq!(
                wide.cards[0].reserves,
                vec![(ROUTE_UNIT_RESERVE.to_string(), unit)]
            );
            assert!(table_on_host(&tabled, &wide), "{} B of room", hi + unit);
            let refused_in = |rows: Vec<u64>, ub: u64, tiered: bool, form: RouteForm| {
                let mut card = whole.cards[0].clone();
                card.reserves = rows
                    .iter()
                    .map(|&b| (ROUTE_UNIT_RESERVE.to_string(), b))
                    .collect();
                match card_route_run(&card, ub, tiered, form) {
                    Err(PlaceError::RouteUnitReserve { got, u, want, .. }) => {
                        assert_eq!(
                            (got, u, want),
                            (rows, ub, route_unit_bytes(ub, tiered, form))
                        );
                    }
                    other => panic!("{rows:?} at {ub}: not refused: {other:?}"),
                }
            };
            let refused = |rows: Vec<u64>, ub: u64, tiered: bool| {
                refused_in(rows, ub, tiered, RouteForm::Rows)
            };
            refused(vec![unit], 4096, true);
            refused(vec![unit + 1], 4096, false);
            refused(vec![unit, unit], 4096, false);
            refused(vec![unit], 2048, false);
            refused(vec![0], 2048, false);
            refused(vec![native], 4096, false);
            refused_in(vec![unit], 4096, false, RouteForm::Native);
        }

        /// A load whose card downs read both forms holds the SwiGLU rows in each, and its gates
        /// and ups the run's rows in each ([`RouteForm::BothRows`]): the plan's run token covers
        /// the route of Qwen4-35B-A3B's widths with every form held, the native FP4 planes beside
        /// the 32-value ones among them. The buffers `CardRoute38::new` makes at a run of
        /// [`CARD_ROUTE_ROWS`] tokens over two card counts [derived, B a run token: in the walk's
        /// room the inputs 6,464 + 2,560 + 1,156, the gate and up rows 32,768, the SwiGLU rows
        /// 5,120 + 2,336 + 17,024 and the down rows 65,536, 132,964; of its own the ids, the
        /// places and a batch's places 96 and the two tables and the map 68 and under]. At
        /// Qwen3.8-Flash-Next's 640 values an expert no down reads the q8_1 form, so its route
        /// never holds the second one. Mutant: `ROUTE_DOWN_TOKEN_BYTES` at 56,000, which covers
        /// this route (115,940) until the q8_1 SwiGLU rows join it.
        #[test]
        fn a_card_route_with_both_down_forms_stays_in_the_plans_run_token() {
            use crate::placement::kernels;
            let (hidden, ff, used, experts) = (2_048u64, 512u64, 8u64, 256u64);
            let run = super::super::CARD_ROUTE_ROWS;
            let slots = run * used;
            let input = kernels::q8_act_bytes(run, hidden)
                + kernels::gemm_act32_bytes(run, hidden)
                + run * kernels::native_fp4_col_bytes(hidden);
            let swiglu32 =
                kernels::gemm_act32_bytes(slots, ff) + slots * kernels::native_fp4_col_bytes(ff);
            let swiglu128 = kernels::q8_act_bytes(slots, ff);
            assert_eq!(
                (input / run, swiglu32 / run, swiglu128 / run),
                (10_180, 7_456, 17_024)
            );
            let room = input + 2 * 4 * slots * ff + swiglu32 + swiglu128 + 4 * slots * hidden;
            let of = |form: RouteForm| super::super::WalkRoute {
                run,
                form,
                tiered: false,
            };
            let counted = run * of(RouteForm::BothRows).room_token_bytes();
            assert!(room <= counted, "{room} B cut, {counted} B planned");
            // One input form of a file whose gates and ups read one: the larger, the q8_1.
            let rows = room
                - kernels::gemm_act32_bytes(run, hidden)
                - run * kernels::native_fp4_col_bytes(hidden);
            let counted = run * of(RouteForm::Rows).room_token_bytes();
            assert!(rows <= counted, "{rows} B cut, {counted} B planned");
            let table = 4 * slots + 8 * (slots / 64 + experts) + 8;
            let own = 3 * 4 * slots + 2 * table + 4 * experts;
            let counted = run * of(RouteForm::BothRows).own_token_bytes();
            assert!(own <= counted, "{own} B made, {counted} B planned");
            for ty in (0..64).map(GgmlType::from_u32) {
                let reads128 = kernels::gemm(ty).is_some_and(|e| !kernels::gemm_reads_blocks32(e));
                assert!(
                    !(reads128 && kernels::down_form_runs(ty, 640)),
                    "{ty}: a q8_1 down of 640 values"
                );
            }
        }

        /// A file's card route form ([`PlanInputs::route_form`]): native on a
        /// native FP4 build over a file whose layers' routed stacks are all
        /// NVFP4, a GGUF's or a folder's rows (a stack past its layers, a
        /// draft's, not read), the rows' form on another build, both rows'
        /// forms with a gate and up of each GEMM (a 32-value down beside
        /// grouped gates and ups adds none); and a
        /// card-experts machine counts its route in the form it is given: at
        /// U 2,048, whose run is the whole ubatch, the native one widens the
        /// walk's room by nothing and the rows' by 175,276 − 156,416 B a
        /// position [derived: 38,625,280 B], both rows' by 3,200 more; at
        /// U 4,096 every form's run of 2,048 stays inside the front's sets;
        /// a host-routed machine counts none.
        #[test]
        fn a_card_route_is_counted_in_its_files_form() {
            use crate::placement::workstation::RTX_3090;
            let mut inputs = routed(inputs());
            assert_eq!(inputs.route_form(true), RouteForm::Rows);
            for t in &mut inputs.model.tensors {
                if t.role == Role::RoutedExperts {
                    t.ty = GgmlType::NVFP4;
                }
            }
            let mut past = inputs.model.tensors[inputs.model.tensors.len() - 1].clone();
            past.layer = Some(LAYERS);
            past.ty = GgmlType::Q8_0;
            inputs.model.tensors.push(past);
            assert_eq!(
                (inputs.route_form(true), inputs.route_form(false)),
                (RouteForm::Native, RouteForm::Rows)
            );
            let last = inputs.model.tensors.len() - 2;
            inputs.model.tensors[last].ty = GgmlType::NVFP4_ROWS;
            assert_eq!(inputs.route_form(true), RouteForm::Native);
            // PIN(2026-12-31): one Q4_K gate beside the NVFP4 ones reads the q8_1 rows beside the
            // 32-value ones, a mix whose load was refused while the route held one form.
            inputs.model.tensors[last].ty = GgmlType::Q4_K;
            assert_eq!(inputs.route_form(true), RouteForm::BothRows);
            let mut types = |gate_up: GgmlType, first: GgmlType, down: GgmlType| {
                for t in &mut inputs.model.tensors {
                    if let Some(l) = t.layer.filter(|_| t.role == Role::RoutedExperts) {
                        let is_down = t.name == crate::arch::names::routed_stacks(l)[2];
                        t.ty = [if l == 0 { first } else { gate_up }, down][usize::from(is_down)];
                    }
                }
                inputs.route_form(true)
            };
            let (q3, q2) = (GgmlType::Q3_K, GgmlType::Q2_0);
            assert_eq!(types(q3, q3, q2), RouteForm::Rows);
            assert_eq!(types(q2, q2, q2), RouteForm::Rows);
            assert_eq!(types(q3, q2, q2), RouteForm::BothRows);
            let scratch = |ub: u64, experts: Experts, form: RouteForm| {
                super::super::machine_for_route(
                    RTX_3090,
                    crate::arch::qwen35moe::place::Stack::q8_blocks32(LAYERS),
                    ub,
                    experts,
                    form,
                )
                .cards[0]
                    .scratch_bytes
            };
            let more = |ub: u64, form: RouteForm| {
                scratch(ub, Experts::Card, form) - scratch(ub, Experts::Card, RouteForm::Native)
            };
            assert_eq!(more(2_048, RouteForm::Rows), 38_625_280);
            assert_eq!(more(2_048, RouteForm::BothRows), 38_625_280 + 2_048 * 3_200);
            assert_eq!(
                (
                    more(4_096, RouteForm::Rows),
                    more(4_096, RouteForm::BothRows)
                ),
                (0, 0)
            );
            assert_eq!(
                scratch(4_096, Experts::Card, RouteForm::Rows),
                super::super::machine_for_experts(
                    RTX_3090,
                    crate::arch::qwen35moe::place::Stack::q8_blocks32(LAYERS),
                    4096,
                    Experts::Card
                )
                .cards[0]
                    .scratch_bytes
            );
            assert_eq!(
                scratch(4_096, Experts::Host, RouteForm::Rows),
                scratch(4_096, Experts::Host, RouteForm::Native)
            );
        }

        /// The walk's room holds each set of a layer's parts from its start, every buffer at the
        /// room's 256 B, at every ubatch a load takes: the bytes a plan counts are the bytes the
        /// load cuts from. The sets' buffers in B a position at Qwen3.8-Flash-Next's widths, the
        /// order `Sets38`, `HcWideScratch::of` and `CardRoute38::new` cut them in; the delta
        /// layer's first one holds the chunk records of a short walk too.
        ///
        /// Mutants: `WALK_ROOM_TOKEN_BYTES` at 133,136, the PLE site's; the fixed bytes at
        /// 144 KiB, two positions' records, which one position's pass; `walk_room_bytes` without the run.
        #[test]
        fn the_walks_room_holds_every_set_from_its_start() {
            use super::super::{CARD_ROUTE_ROWS, UBATCH_PLANNED, WalkRoute, walk_room_bytes};
            let taken = |bytes: u64| bytes.next_multiple_of(256);
            let set = |rows: u64, cells: &[u64]| cells.iter().map(|b| taken(rows * b)).sum::<u64>();
            let attn = 24_576u64;
            let delta = [24_576, 384, 40_960, 192, 192, 24_576];
            let selecting = [49_152, 2_048, 2_048, 512, 2_048];
            let ple = [40_960, 10_240, 40_960, 40_960, 16];
            let mix = [
                40_960, 10_240, 1_280, 1_280, 1_296, 1_280, 640, 4, 320, 40, 40, 40_960,
            ];
            let shared = [2_560u64; 3];
            let route = [
                // The inputs: the q8_1 form, the 32-value one, the native one.
                2_560, 3_072, 2_560, 320, 80, 2_560, 320, 320, 1_280, 160, 4,
                // The SwiGLU's 32-value form and its native one, the gate and the up, the down.
                6_400, 800, 800, 3_200, 400, 40, 25_600, 25_600, 102_400,
            ];
            for u in [1, 2, 5, 6, 8, 64, 511, 512, 2_048, 2_049, UBATCH_PLANNED] {
                // A walk of up to 16 positions behind a carry of 16 spans two chunks of 16 rows,
                // 107,520 B each, and the lead word.
                let records = if u <= 5 { 215_044 - u * 40_960 } else { 0 };
                let front = [
                    taken(u * attn) + taken(u * 40_960 + records) + set(u, &delta),
                    taken(u * attn) + set(u, &selecting),
                    set(u, &ple),
                    set(u, &mix),
                    set(u, &shared),
                ];
                let most = front.into_iter().max().expect("five sets");
                let room = walk_room_bytes(u, None);
                assert!(most <= room, "{u} rows: {most} B cut, {room} B planned");
                for run in [u.min(CARD_ROUTE_ROWS), u] {
                    let held = most.max(set(run, &route));
                    let room = walk_room_bytes(
                        u,
                        Some(WalkRoute {
                            run,
                            form: RouteForm::BothRows,
                            tiered: false,
                        }),
                    );
                    assert!(
                        held <= room,
                        "{u} rows, runs of {run}: {held} B cut, {room} B planned"
                    );
                }
            }
            let huge = WalkRoute {
                run: u64::MAX,
                form: RouteForm::Rows,
                tiered: false,
            };
            assert_eq!(walk_room_bytes(u64::MAX, Some(huge)), u64::MAX);
        }
    }

    /// Plan (b′)'s machine ([`super::machine_bp`]): the A6000 as
    /// [`super::machine_for_experts`] lays it out under the card experts, its
    /// scratch with the tier join's beside it, the draft's bytes its one
    /// named reserve when given; the 3090 a tier with no stage and the tier's
    /// prompt batch as its one reserve; the host's reserves the
    /// workstation's and the tier's rows. The tier's prompt batch at U 4,096
    /// and 512 [derived: cols = U, 10 slots a column of 2,560 values; staging
    /// 4·cols·2560 + 4·slots + 8,592·cols + 4·slots·2560, the block route's
    /// scratch (run = min(cols, 2,048) tokens of 170,232 B, 40 B a column of
    /// ranks, two tables of S = 10·run slots at 4·S + 8·(S/64 + 512) + 8 B,
    /// two maps of 513 words: 348,980,248 at 4,096, 87,233,816 at 512), host
    /// 2·(4·slots·2560 + 4·slots)]; the tier join at U 4,096: 2,048 ·
    /// 102,400 + 2,048 · 102,440 + 4,096 · 80 = 419,840,000 B. The stage card's draft reserve is checked against what
    /// the plan needs.
    mod bp {
        use super::super::{
            Experts, MTP_RESERVE, PlaceError, card_tier_join_bytes, check_draft_reserve,
            machine_bp, machine_for_experts, tier_batch_of,
        };
        use crate::placement::workstation::{
            A6000, CONTEXT, MARGIN, OS_RESERVE, RTX_3090, SCRATCH, TIER_BATCH_HOST_RESERVE,
            TIER_BATCH_RESERVE, TierBatchBytes,
        };

        // PIN(2026-10-02): the tier's block scratch is its block route's
        // with the run's down rows and the block's ranks (q38tier2b: the tier
        // packs its slots' rows by rank for the copy engine), and the A6000's
        // scratch gains the tier join's unit-wide card rows, places and
        // ranks; derivation in the doc.
        // PIN(2027-01-01): 419,840,000 and 42,813,440 (were 210,124,800 and 40,960): the route the
        // join is counted past keeps its run's down rows in the walk's room, which a join's cannot
        // be: 102,400 B a run token, 2,048 and 512 of them, less the room that route widens at a
        // whole-ubatch run, 512 · (175,276 − 156,416).
        #[test]
        fn tier_batch_at_two_ubatches() {
            assert_eq!(card_tier_join_bytes(4096), 419_840_000);
            assert_eq!(card_tier_join_bytes(512), 42_813_440);
            assert_eq!(
                tier_batch_of(2560, 10, 4096),
                TierBatchBytes {
                    staging: 496_730_112,
                    scratch: 348_980_248,
                    host: 839_188_480,
                    leg: None,
                }
            );
            assert_eq!(
                tier_batch_of(2560, 10, 512),
                TierBatchBytes {
                    staging: 62_091_264,
                    scratch: 87_233_816,
                    host: 104_898_560,
                    leg: None,
                }
            );
        }

        #[test]
        fn the_machine_of_plan_bp() {
            let batch = tier_batch_of(2560, 10, 4096);
            for draft in [None, Some(2_843_762_444u64)] {
                let m = machine_bp(
                    crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
                    4096,
                    draft,
                    batch,
                );
                let a = machine_for_experts(
                    A6000,
                    crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
                    4096,
                    Experts::Card,
                );
                let [stage] = m.cards.as_slice() else {
                    panic!("{} stage cards", m.cards.len())
                };
                let want = draft.map(|b| (MTP_RESERVE.to_string(), b));
                assert_eq!(stage.reserves, want.into_iter().collect::<Vec<_>>());
                let s = &a.cards[0];
                assert_eq!(
                    (
                        &stage.name,
                        stage.usable_bytes,
                        stage.context_bytes,
                        stage.scratch_bytes - card_tier_join_bytes(4096),
                        stage.margin_bytes,
                        stage.granule_bytes,
                        &stage.layers,
                        stage.head,
                        stage.token_embedding
                    ),
                    (
                        &s.name,
                        s.usable_bytes,
                        s.context_bytes,
                        s.scratch_bytes,
                        s.margin_bytes,
                        s.granule_bytes,
                        &s.layers,
                        s.head,
                        s.token_embedding
                    )
                );
                let [tier] = m.tiers.as_slice() else {
                    panic!("{} tiers", m.tiers.len())
                };
                assert_eq!(tier.name, RTX_3090.name);
                assert_eq!(tier.usable_bytes, RTX_3090.usable_bytes());
                assert_eq!(
                    (
                        tier.context_bytes,
                        tier.scratch_bytes,
                        tier.margin_bytes,
                        tier.layers.clone(),
                        tier.head,
                        tier.token_embedding
                    ),
                    (CONTEXT, SCRATCH, MARGIN, 0..0, false, false)
                );
                assert_eq!(
                    tier.reserves,
                    vec![(TIER_BATCH_RESERVE.to_string(), 845_710_360)]
                );
                let names: Vec<&str> = m.host().reserves.iter().map(|(n, _)| n.as_str()).collect();
                // PIN(2026-10-07): the OS reserve and the tier batch's rows;
                // was [ROW_CACHE_RESERVE, OS_RESERVE, TIER_BATCH_HOST_RESERVE].
                // workstation::host() carries the OS's reserve alone: the row
                // reserve is a plan's, set aside while its row-gathered tables
                // lie on the NVMe tier (HostTotals::row_reserve_bytes), so the
                // machine's list is its host's plus the tiers' batch rows.
                assert_eq!(names, [OS_RESERVE, TIER_BATCH_HOST_RESERVE]);
                assert_eq!(m.host().reserves[1].1, 839_188_480);
                assert_eq!(m.host().usable_bytes, a.host().usable_bytes);
            }
        }

        #[test]
        fn the_draft_reserve_is_the_plans_own() {
            let batch = tier_batch_of(2560, 10, 4096);
            let plain = machine_bp(
                crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
                4096,
                None,
                batch,
            );
            let drafted = machine_bp(
                crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
                4096,
                Some(100),
                batch,
            );
            assert!(check_draft_reserve(&plain, None).is_ok());
            assert!(check_draft_reserve(&drafted, Some(100)).is_ok());
            let mut twice = machine_bp(
                crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
                4096,
                Some(100),
                batch,
            );
            twice.cards[0].reserves.push((MTP_RESERVE.to_string(), 100));
            for (m, want, got) in [
                (&plain, Some(100), vec![]),
                (&drafted, None, vec![100]),
                (&drafted, Some(101), vec![100]),
                (&twice, Some(100), vec![100, 100]),
            ] {
                match check_draft_reserve(m, want) {
                    Err(PlaceError::DraftReserve {
                        card,
                        got: g,
                        want: w,
                    }) => {
                        assert_eq!((card.as_str(), &g, w), (A6000.name, &got, want));
                    }
                    other => panic!("want {want:?} got {got:?}: {other:?}"),
                }
            }
        }
    }

    /// A unified card's stage reserves the activations' MMA forms for the
    /// ubatch its machine is made for, 14,772 B a position, which a load
    /// reads at that ubatch or a smaller one; a discrete card reserves none,
    /// and its load reads 0. A short row and two rows are refused by name.
    // PIN(2026-10-24): replaces a_unified_stage_reserves_the_bf16_form; the
    // reserve now holds the MXFP8 forms beside the BF16 one.
    #[test]
    fn a_unified_stage_reserves_the_act_forms() {
        use super::{ACT_FORMS_RESERVE, Experts, PlaceError, act_forms_bytes, machine_for_experts};
        use crate::placement::workstation::{A6000, CardSpec};

        let unified = CardSpec {
            integrated: true,
            free_bytes: Some(A6000.usable_bytes()),
            ..A6000
        };
        for ub in [512, 4096] {
            let stage = machine_for_experts(
                unified,
                crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
                ub,
                Experts::Card,
            )
            .cards[0]
                .clone();
            assert_eq!(
                stage.reserves,
                vec![(ACT_FORMS_RESERVE.to_string(), ub * 14_772)]
            );
            for at in [ub, ub / 2] {
                assert_eq!(act_forms_bytes(&stage, at).expect("the form"), ub * 14_772);
            }
            let discrete = machine_for_experts(
                A6000,
                crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
                ub,
                Experts::Card,
            )
            .cards[0]
                .clone();
            assert!(discrete.reserves.is_empty(), "{:?}", discrete.reserves);
            assert_eq!(act_forms_bytes(&discrete, ub).expect("no form"), 0);
        }
        let mut card = machine_for_experts(
            unified,
            crate::arch::qwen35moe::place::Stack::q8_blocks32(48),
            512,
            Experts::Card,
        )
        .cards[0]
            .clone();
        for rows in [vec![512 * 14_772 - 1], vec![512 * 14_772; 2]] {
            card.reserves = rows
                .iter()
                .map(|&b| (ACT_FORMS_RESERVE.to_string(), b))
                .collect();
            match act_forms_bytes(&card, 512) {
                Err(PlaceError::ActFormsReserve { got, u, want, .. }) => {
                    assert_eq!((got, u, want), (rows, 512, 512 * 14_772));
                }
                other => panic!("{rows:?}: not refused: {other:?}"),
            }
        }
    }
}
