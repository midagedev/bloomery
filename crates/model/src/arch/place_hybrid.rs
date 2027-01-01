//! A hybrid file planned onto a machine: the one path from a family's headers to a plan that keeps
//! its invariants, for every family whose body mixes with GQA layers (a plane, or a ring for a window
//! layer, and an index key row a position for a layer that selects blocks), latent layers (a row a
//! position, or a ring, a pooled row every `ratio` positions and a compressor's state for a layer
//! that compresses) and delta-rule layers (a state and a conv ring), routes every layer's experts and
//! puts the rest of them on the host. A
//! family reads its headers into a [`ModelSpec`] and its tensors' roles ([`PlanInputs::new`]); what
//! the layers hold is read off the description ([`KvLayout::of_visits`]), the program off its architecture
//! ([`program_of`]), and the placement runs the expert rule on the layers whose stacks the card
//! experts read ([`placement::plan_routed`]). What stays in a family is what an architecture fact
//! forces: the keys it reads, the layers it refuses, the engine's name in the refusals that name it.
//!
//! The plan refuses by name a machine that hangs an expert tier card where the family's body serves
//! none ([`PlanInputs::tier_reserve`]), a context of no position and, unless the loader explicitly
//! serves the common NVMe tier ([`PlanInputs::with_nvme_tier`]), a host room that pages any expert
//! ([`PlaceError::NoNvmeTier`]).
//!
//! A body that makes buffers beside the plan's terms on its card (the prompt batch's rows) states
//! their bytes in [`PlanInputs::prompt_reserve`]: the expert rule spreads within the card's budget
//! less them ([`placement::plan_routed_reserving`]) and a card that cannot hold them beside its
//! other terms is refused by name ([`PlaceError::PromptOver`]); the plan counts them as the stage
//! card's prompt term ([`CardTotals::grow_prompt`]). The family that makes the buffers
//! owns the formula of their bytes; the body holds its allocation to the same figure.

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::Range;

use bloomery_levers::{KvFloor, KvHost};
use bloomery_placement::slots::{SeqTerms, Stores, kv_host_room, layer_padding, room_spare};
use models::{
    Compress, Compressor, DeltaRule, Ffn, Gqa, IndexKeys, Latent, LoopSpec, Mixer, ModelSpec,
    PoolRule, RopeMode, Selector, Source,
};
use runtime::seqstate::{Price, pinned};
use runtime::stores::{self, PosLayout, Rows};

use crate::arch::kv_quant::{KvPair, KvSideFmt};
use crate::arch::{coverage, names};
use crate::placement::accepts::{leg_down_forms, program_of, routed_rule};
use crate::placement::ctx_ask::{PlanRefusal, Short, Side};
use crate::placement::elastic;
use crate::placement::graphs::graph_bytes;
use crate::placement::kernels::ffn::{RoutedBatch, WideBlock, WideForms};
use crate::placement::workstation::{self, HostNeed, HostRead, TierLegScratch};
use crate::placement::{
    self, Card, CardFormat, KvBytes, KvDefault, Machine, ModelTensors, PlacementError, Plan,
    PlanLevers, Unimplemented, Violation, checked_beside, joined, kernels,
};

// The prompt batch a window ring keeps room for is the batch the card walks the prompt in.
const _: () = assert!(stores::PROMPT_BATCH == crate::moe::UNION_MAX_COLS as u64);

/// The names of a relative-position bias visit's two room planes, in the order
/// [`KvLayout::rel_bias_rooms`] declares them a visit and a body builds them: the K plane, then
/// the V plane.
pub const REL_BIAS_ROOMS: [&str; 2] = ["rel_k", "rel_v"];

/// The names of a latent layer's room buffers ([`KvLayout::with_latent_rooms`]): its cached rows, the
/// index keys its indexer writes, and the ring a loop's later passes write behind the rows.
pub const LATENT_ROOM: &str = "latent rows";
pub const INDEX_ROOM: &str = "index keys";
pub const LATENT_RING: &str = "latent ring";

/// The columns a GEMM tile holds (the route's tile table) and the values a 32-value form's step
/// covers, as the prompt batches' wide forms and routes are sized by them; a body holds each equal
/// to the kernels' by assertion.
pub const GEMM_TILE_COLS: usize = 64;
/// See [`GEMM_TILE_COLS`].
pub const GEMM32_STEP: usize = 64;

/// Card bytes of the q8 blocks of 32 of `cols` columns of `k` values (Q8_0 and Q5_0 sites' input,
/// `GemmAct32`, [`gemm_act32_bytes`](crate::placement::kernels::gemm_act32_bytes)).
const fn act32_bytes(cols: usize, k: usize) -> usize {
    crate::placement::kernels::gemm_act32_bytes(cols as u64, k as u64) as usize
}

/// The most card bytes the forms a GEMM reads take at `k` values a column, `cols` columns: both,
/// where the width allows them. The load makes the ones its sites' types read.
#[must_use]
pub const fn wide_bytes(cols: usize, k: usize) -> usize {
    let q128 = if k.is_multiple_of(256) {
        kernels::q8_act_bytes(cols as u64, k as u64) as usize
    } else {
        0
    };
    let q32 = if k.is_multiple_of(32) {
        act32_bytes(cols, k)
    } else {
        0
    };
    q128 + q32
}

/// Card bytes of the GEMM route's table of `cols` slots over one expert: the slot list, the tiles
/// (a [`GEMM_TILE_COLS`] column tile each, and the expert's), the two counts and the all-zero ids.
#[must_use]
pub const fn route_bytes(cols: usize) -> usize {
    match kernels::ffn::dense_route_bytes(cols as u64) {
        Some(bytes) => bytes as usize,
        None => panic!("route_bytes: route table bytes overflow u64"),
    }
}

/// The forms a ring pass's route GEMMs read their rows in, by the stacks' file types: the gate's and
/// up's (one type, so one form), then the down's — `true` where the kernel table's GEMM entry for
/// the type reads q8 blocks of 32 (`kernels::gemm_reads_blocks32`, `GemmAct32`), `false` for the
/// grouped GEMM's q8_1 blocks of 128 (`GemmAct`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingForms {
    pub gate_up32: bool,
    pub down32: bool,
}

impl RingForms {
    /// Both reads in the 32-value form.
    pub const BLOCKS32: RingForms = RingForms {
        gate_up32: true,
        down32: true,
    };

    /// The forms of a gate and up of type `gate_up` and a down of type `down`; `None` where the
    /// kernel table names no route GEMM for one of them.
    #[must_use]
    pub const fn of(gate_up: gguf::GgmlType, down: gguf::GgmlType) -> Option<RingForms> {
        match (kernels::gemm(gate_up), kernels::gemm(down)) {
            (Some(g), Some(d)) => Some(RingForms {
                gate_up32: kernels::gemm_reads_blocks32(g),
                down32: kernels::gemm_reads_blocks32(d),
            }),
            _ => None,
        }
    }

    /// The one pair of forms a ring pass reads every layer in, by each one's gate, up and down types;
    /// `None` where two layers' differ, where a layer's gate and up are of two types, which no half of
    /// a ring holds, where no route GEMM reads a type, and over no layer.
    #[must_use]
    pub fn shared(layers: &[[gguf::GgmlType; 3]]) -> Option<RingForms> {
        let of =
            |&[gate, up, down]: &[_; 3]| (gate == up).then(|| RingForms::of(gate, down)).flatten();
        let first = of(layers.first()?);
        first.filter(|_| layers.iter().all(|l| of(l) == first))
    }
}

/// The forms a plan prices a ring pass in over `model`'s routed layers (`stacks(l)`, the gate, up
/// and down of layer `l`): a role is the grouped GEMM's form where any layer's type reads it, the
/// larger of the two, else the 32-value form; a layer whose types no route GEMM reads, or that
/// holds no routed stacks, adds nothing.
#[must_use]
pub fn ring_forms_planned(
    model: &ModelTensors,
    stacks: impl Fn(usize) -> [String; 3],
) -> RingForms {
    let ty = |name: &String| model.tensors.iter().find(|t| &t.name == name).map(|t| t.ty);
    let mut forms = RingForms::BLOCKS32;
    for l in 0..model.layers {
        let [gate, _, down] = stacks(l);
        let Some(f) = ty(&gate)
            .zip(ty(&down))
            .and_then(|(g, d)| RingForms::of(g, d))
        else {
            continue;
        };
        forms.gate_up32 &= f.gate_up32;
        forms.down32 &= f.down32;
    }
    forms
}

/// Card bytes of `cols` columns of `k` values in one route GEMM's read form: the 32-value
/// form's where `blocks32`, else the grouped GEMM's q8_1 blocks of 128.
const fn ring_act_bytes(cols: usize, k: usize, blocks32: bool) -> usize {
    if blocks32 {
        act32_bytes(cols, k)
    } else {
        kernels::q8_act_bytes(cols as u64, k as u64) as usize
    }
}

/// Card bytes of a prompt batch's ring pass over a half of `half` slots of the expert stream's ring
/// with both reads in the 32-value form ([`ring_pass_bytes_in`] at [`RingForms::BLOCKS32`]).
#[must_use]
pub const fn ring_pass_bytes(
    rows: usize,
    n_used: usize,
    n: usize,
    ff: usize,
    half: usize,
) -> usize {
    ring_pass_bytes_in(rows, n_used, n, ff, half, RingForms::BLOCKS32)
}

/// Card bytes of a prompt batch's ring pass over a half of `half` slots of the expert stream's ring
/// (the ring GEMM buffers, made when the stream starts): the batch's `rows` normed rows of `n`
/// values in the gate's and up's form, every slot's gate and up rows (`rows · n_used` slots of
/// `ff` f32 values each), their SwiGLU in the down's form and the route table of those slots over
/// the half, the forms `forms`. The one formula of those bytes: the body holds its made bytes to
/// it.
#[must_use]
pub const fn ring_pass_bytes_in(
    rows: usize,
    n_used: usize,
    n: usize,
    ff: usize,
    half: usize,
    forms: RingForms,
) -> usize {
    let slots = rows * n_used;
    ring_act_bytes(rows, n, forms.gate_up32)
        + ring_act_bytes(slots, ff, forms.down32)
        + route_pass_bytes(slots, ff, half)
}

/// Card bytes of a route GEMM pass over `slots` slots of a stack of `experts` beside the forms its
/// stacks read: every slot's gate and up rows of `ff` f32 values each and the route table.
#[must_use]
pub const fn route_pass_bytes(slots: usize, ff: usize, experts: usize) -> usize {
    let routed = if experts < slots { experts } else { slots };
    let zeros = if experts == 1 { slots } else { 0 };
    let route = 4 * (slots + 2 * (slots / GEMM_TILE_COLS + routed) + 2 + zeros);
    2 * 4 * slots * ff + route
}

/// The card bytes a prompt call's expert stream takes beside the plan's terms
/// (`BLOOMERY_XSTREAM=split`), the rule every family's streaming plan keeps room by: the ring's two
/// halves of `half` slots of [`stream_slot_bytes`], and `beside`, what the body makes for the
/// ring's pass. Refused as [`stream_slot_bytes`] refuses.
pub fn stream_ring_bytes(
    model: &ModelTensors,
    stacks: impl Fn(usize) -> [String; 3],
    (n_expert, half): (u64, u64),
    beside: u64,
) -> Result<u64, PlacementError> {
    Ok(ring_halves_bytes(stream_slot_bytes(model, stacks, n_expert)?, half) + beside)
}

/// The ring's two halves of `half` slots of `slot` bytes: the part of every family's ring bytes
/// ([`stream_ring_bytes`], a planned-last ring's term) that the stream's ring buffers take. The one
/// formula of it.
#[must_use]
pub const fn ring_halves_bytes(slot: u64, half: u64) -> u64 {
    2 * half * slot
}

/// The shape of the ring pass's GEMM buffers ([`ring_pass_bytes_in`]) a family's body makes over a
/// half of the stream's ring: the rows of a prompt batch, the picks a row, the model's width, an
/// expert's width and the forms the routed stacks read.
#[derive(Clone, Copy, Debug)]
pub struct RingPass {
    pub rows: usize,
    pub n_used: usize,
    pub n: usize,
    pub ff: usize,
    pub forms: RingForms,
}

/// The facts a family gives the one ring rule: `floor` slots a half reserved before the experts,
/// a slot of `slot` bytes ([`stream_slot_bytes`]) and the pass's shape. The ring's card bytes at a
/// half are [`StreamRing::bytes`]; the plan grows the half past the floor from the headroom
/// ([`plan_ring_last`]) up to the most host experts a layer leaves.
#[derive(Clone, Copy, Debug)]
pub struct StreamRing {
    pub floor: u64,
    pub slot: u64,
    pub pass: RingPass,
}

impl StreamRing {
    /// The ring pass's buffers over a half of `half` slots.
    #[must_use]
    pub fn pass_bytes(&self, half: u64) -> u64 {
        let p = &self.pass;
        ring_pass_bytes_in(p.rows, p.n_used, p.n, p.ff, half as usize, p.forms) as u64
    }

    /// The ring's card bytes over a half of `half` slots: its two halves and the pass's buffers.
    #[must_use]
    pub fn bytes(&self, half: u64) -> u64 {
        ring_halves_bytes(self.slot, half) + self.pass_bytes(half)
    }
}

/// The card bytes the stream's ring buffers may take on `plan`'s stage card under `inputs`
/// ([`ring_room_of`] of the ring `inputs` carry); 0 for inputs that carry none.
#[must_use]
pub fn planned_room_cap<H>(plan: &Plan<'_>, inputs: &PlanInputs<H>) -> u64 {
    inputs
        .ring
        .as_ref()
        .map_or(0, |ring| ring_room_of(plan, ring))
}

/// The card bytes `ring`'s buffers may take on `plan`'s stage card, the cap every family that
/// streams gives its ring (`XCfg::room_cap`): the card's ring term less the pass over the planned
/// half ([`ring_room_cap`]); 0 for a plan that counts no ring term, whose stream the ring's start
/// refuses by name, so a ring never takes card bytes the plan does not count.
#[must_use]
pub fn ring_room_of(plan: &Plan<'_>, ring: &StreamRing) -> u64 {
    plan.cards
        .first()
        .filter(|_| counts_ring(plan))
        .map_or(0, |stage| {
            ring_room_cap(stage.ring_bytes, ring.pass_bytes(stage.ring_half))
        })
}

/// Whether `plan`'s stage card counts a ring term (a half of at least one slot): a plan that
/// counts none gives the ring no card bytes ([`ring_room_of`]).
#[must_use]
pub fn counts_ring(plan: &Plan<'_>) -> bool {
    plan.cards.first().is_some_and(|c| c.ring_half > 0)
}

/// The fewest slots a half of the ring may hold: fewer, and the ring's bytes would not pay for its
/// launches. The expert stream refuses a ring of a smaller half (`XCfg::min_half`) by name at the
/// load ([`plan_ring_last`] does not).
pub const MIN_HALF: usize = 8;

/// The ring, the one rule of every family that streams: a reserved floor of `floor` slots a half,
/// counted before the experts, then grown last from what every other term leaves up to `cap`
/// slots (the most host experts a layer leaves). The half is the largest of at most `cap` slots
/// whose ring `bytes_of(half)` fits `room` (the headroom less the margin and what the caller
/// counts past the totals, with the floor's bytes still inside it), never under `floor`: the floor
/// is reserved, so it holds whatever the room. A floor at `cap` is a fixed ring and searches
/// nothing. `Some((half, bytes))`, `None` when the ring is of no slot. The caller counts the bytes
/// as the card's ring term ([`CardTotals::grow_ring`](crate::placement::CardTotals::grow_ring)).
#[must_use]
pub fn plan_ring_last(
    room: u64,
    (floor, cap): (u64, u64),
    bytes_of: impl Fn(u64) -> u64,
) -> Option<(u64, u64)> {
    let half = if floor >= cap {
        floor
    } else {
        floor.max(largest_half(room, cap, &bytes_of))
    };
    (half > 0).then(|| (half, bytes_of(half)))
}

/// The card bytes the stream's ring buffers may take under a ring term of `term` bytes whose ring
/// pass makes `pass` of them: the cap every family gives its ring (`XCfg::room_cap`), so the ring
/// made never passes the term.
#[must_use]
pub const fn ring_room_cap(term: u64, pass: u64) -> u64 {
    term.saturating_sub(pass)
}

/// Card bytes of the ring pass's route of a Qwen3.8-style walk over a half of `half` slots: the
/// GEMM route's table of `slots` slots ([`ring_pass_bytes_in`]'s route terms, the one form of
/// them) and the two selection lists of `slots` four-byte words the walk's card route keeps beside
/// it (`wide38`'s `arm_ring`). The ring a body of that walk makes holds these beside its two
/// halves ([`stream_ring_bytes`] with this as `beside`).
#[must_use]
pub const fn ring_route_bytes(slots: usize, half: usize) -> u64 {
    let routed = if half < slots { half } else { slots };
    let zeros = if half == 1 { slots } else { 0 };
    let table = 4 * (slots + 2 * (slots / GEMM_TILE_COLS + routed) + 2 + zeros);
    (table + 2 * 4 * slots) as u64
}

/// The largest half of at most `max_half` slots whose ring `bytes_of(half)` fits `room`; 0 when
/// not even one slot's ring fits. `bytes_of` should not shrink as the half grows; the one point it
/// does is a half of one slot, whose route holds the all-zero ids ([`ring_route_bytes`]), so a
/// search may pass over a half of one the room holds. The half returned always fits `room`.
#[must_use]
pub fn largest_half(room: u64, max_half: u64, bytes_of: impl Fn(u64) -> u64) -> u64 {
    let (mut lo, mut hi) = (0, max_half);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if bytes_of(mid) <= room {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// A slot of the expert stream: the widest layer's expert at its routed stacks' file bytes per
/// expert (`stacks(l)`, the gate, up and down of layer `l` of `model`'s `n_expert`-expert stacks; a
/// layer with none of the three streams nothing), plus the four-byte f32 tensor scale an expert of
/// each stack in [`CardFormat::Nvfp4Planes`] carries beside its planes. The ring's card slots and
/// the lane's pinned host staging slots are of these bytes. Refused by name: a layer that holds
/// some of its three stacks and not all, and a stack that is not one of `n_expert` experts.
pub fn stream_slot_bytes(
    model: &ModelTensors,
    stacks: impl Fn(usize) -> [String; 3],
    n_expert: u64,
) -> Result<u64, PlacementError> {
    let mut slot = 0;
    for l in 0..model.layers {
        let names = stacks(l);
        let found: Vec<_> = names
            .iter()
            .map(|name| model.tensors.iter().find(|t| &t.name == name))
            .collect();
        if found.iter().all(Option::is_none) {
            continue;
        }
        let mut expert = 0;
        for (name, t) in names.iter().zip(found) {
            let t = t.ok_or_else(|| PlacementError::Tensor {
                name: name.clone(),
                detail: "is not in the file: the stream's ring holds a layer's three routed stacks"
                    .to_string(),
            })?;
            expert += placement::per_expert(t, n_expert)?.1;
            if CardFormat::of_routed(t.ty) == Some(CardFormat::Nvfp4Planes) {
                expert += 4;
            }
        }
        slot = slot.max(expert);
    }
    Ok(slot)
}

/// A slot of the expert stream's ring as `XStream::new` makes it: each routed stack's widest
/// expert over the layers (`stacks(l)`, the gate, up and down of layer `l`; the four-byte f32
/// tensor scale an expert of a stack in [`CardFormat::Nvfp4Planes`] carries beside its planes
/// counted in it), rounded to the GEMMs' 16-byte stack alignment, summed. At least
/// [`stream_slot_bytes`], which sums the widest layer's unrounded stacks. Refused as it refuses.
pub fn ring_slot_bytes(
    model: &ModelTensors,
    stacks: impl Fn(usize) -> [String; 3],
    n_expert: u64,
) -> Result<u64, PlacementError> {
    stream_slot_bytes(model, &stacks, n_expert)?;
    let mut widest = [0u64; 3];
    for l in 0..model.layers {
        for (w, name) in widest.iter_mut().zip(stacks(l)) {
            let Some(t) = model.tensors.iter().find(|t| t.name == name) else {
                continue;
            };
            let mut expert = placement::per_expert(t, n_expert)?.1;
            if CardFormat::of_routed(t.ty) == Some(CardFormat::Nvfp4Planes) {
                expert += 4;
            }
            *w = (*w).max(expert);
        }
    }
    Ok(widest.iter().map(|w| w.next_multiple_of(16)).sum())
}

/// The card bytes a tiered load makes beside the prompt batch's reserve: per routed slot of the
/// prompt batch's `rows` rows (`n_used` a row), the tier place, the copy of it the join reads and
/// the copy of the slot's route weight, three four-byte words.
#[must_use]
pub const fn tier_places_bytes(rows: usize, n_used: usize) -> u64 {
    match kernels::ffn::tier_places_bytes(rows as u64, n_used as u64) {
        Some(bytes) => bytes,
        None => panic!("tier_places_bytes: slot bytes overflow u64"),
    }
}

/// What a plan of a hybrid file is made from, read from its headers. `H` is the family's own
/// hyperparameters, carried for its body and never read here.
#[derive(Clone, Debug)]
pub struct PlanInputs<H> {
    /// The file's hyperparameters.
    pub hp: H,
    /// Every tensor with its role, and the model's layer and expert counts.
    pub model: ModelTensors,
    /// The typed model description the coverage check reads.
    pub spec: ModelSpec,
    /// Each trunk layer's stores.
    pub kv: KvLayout,
    /// The host's available bytes when the inputs were read, with the reading that decided
    /// ([`workstation::host_available_read`]): the routed experts the room cannot hold follow it to
    /// the NVMe tier ([`placement::expert_nvme_tier`]). A body without that loader contract refuses
    /// a plan that pages experts ([`PlaceError::NoNvmeTier`]). A gate that plans an arm by a room of
    /// its own sets it, read [`HostRead::Given`].
    ///
    /// The effective room is [`Plan::plan_at`]'s: the reading's plan room,
    /// capped by the machine's host room and unified pool.
    pub room: (u64, HostRead),
    /// The arena's bytes `BLOOMERY_NVTIER_BYTES` gave the split dial
    /// ([`workstation::nvtier_arena_given`]), `None` unset; the split takes it as its `given`. A
    /// gate that plans an arm by an arena of its own sets it.
    pub arena: Option<u64>,
    /// The card bytes the load makes beside the plan's terms, its prompt batch's buffers: every
    /// card keeps them out of the expert budget ([`placement::plan_routed_reserving`]), and the
    /// body refuses a load whose made bytes pass them. 0 for a family whose body makes none.
    pub prompt_reserve: u64,
    /// The card bytes of the verify a draft's window runs, which the load then makes beside the
    /// prompt pass's ([`PlanInputs::prompt_batch_bytes`] counts both); 0 for a load with none.
    pub verify_reserve: u64,
    /// The card bytes a load of several resident sequences makes beside their stores, by the count a
    /// plan is made for ([`PlanInputs::plan_with_slots`]); nothing at one.
    pub slot_reserve: SlotReserve,
    /// The host bytes the load makes and holds for its prompt pass, page-locked: the plan's host
    /// prompt term ([`Plan::host_prompt_at_load`]). 0 for a family whose pass makes none.
    pub prompt_host: u64,
    /// What the body's checkpoints pin on the host for the load's life, by the context a plan is made
    /// for: counted beside [`PlanInputs::prompt_host`]. `None` for a body that takes none, and for one
    /// whose seat reserves them on the machine it plans on.
    pub checkpoints: Option<CheckpointHost>,
    /// `None` for a family whose body hangs no expert tier card: a machine that names one is
    /// refused by name ([`PlaceError::Tier`]). `Some(bytes)` for a body that serves one: the card
    /// keeps `bytes` more than [`PlanInputs::prompt_reserve`] on a machine that names a tier card,
    /// the buffers only a tiered load makes.
    pub tier_reserve: Option<u64>,
    /// A slot of the expert stream's ring for a load whose prompt calls stream their host experts
    /// ([`PlanInputs::streaming`], [`stream_slot_bytes`]); 0 for a load that does not stream. The
    /// stream's lane pins its host staging in slots of these bytes for the load's life, which the
    /// seat reserves on the plan's host (`workstation::XSTREAM_STAGING_RESERVE`).
    pub stream_slot: u64,
    /// The ring a streaming load plans ([`PlanInputs::streaming`]): its floor's bytes are a part of
    /// [`PlanInputs::prompt_reserve`], reserved before the experts, and the plan counts the ring as
    /// the card's ring term ([`CardTotals::ring_bytes`]), grown past the floor last. `None` for a
    /// load that streams none.
    pub ring: Option<StreamRing>,
    /// Whether the loader serves the common host-run NVMe arena. Opt-in only: a plan cannot
    /// promise paging merely because the placement can split the expert stacks.
    nvme_tier: bool,
    /// Whether a split plan takes at least the arena's floor when the lever leaves it unset
    /// ([`PlanInputs::with_pass_arena`]); off, the split dial's default.
    pass_arena: bool,
    /// Whether the pass the reserve is of runs only on a load whose routed experts are all on the
    /// cards ([`PlanInputs::card_whole`]).
    card_whole: bool,
    /// The engine the refusals that name one name.
    engine: &'static str,
    /// The page a host-capable room takes on the stage card (`gpu`'s `host_page`): what a plan
    /// under `BLOOMERY_KV_HOST` `spill` or `all` counts the host-able rooms' pages at
    /// ([`kv_host_room`]) and rounds them at ([`room_padding`]); a plan under either with none
    /// is refused by name. `None` unset and under `off`: a binary that plans under the lever
    /// reads it once and sets it, as a gate sets [`PlanInputs::room`].
    pub kv_host_page: Option<u64>,
    /// The stage card's allocation granularity (`gpu-gates`' `stage_page`), the page a card room
    /// backs its rows by: set, the plan counts the rooms' page rounding and the device's spare
    /// page on card 0 ([`room_padding`]) beside the stores; `None`, it counts neither.
    pub room_page: Option<u64>,
    /// The rooms' backing an unset `BLOOMERY_KV_HOST` names on a server of this family
    /// ([`PlanInputs::with_kv_host_unset`]); `None`, the common server's.
    kv_host_unset: Option<KvHost>,
}

/// The pages a binary reads once from the stage card for a plan under the K/V levers: what the run
/// reads ([`PlanInputs::room_pages`]) and a load that reads the file's headers again takes
/// ([`PlanInputs::set_room_pages`]), so the load's plan counts the rounding the run's did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoomPages {
    /// [`PlanInputs::room_page`].
    pub room: Option<u64>,
    /// [`PlanInputs::kv_host_page`].
    pub kv_host: Option<u64>,
}

/// What a recurrent body's checkpoints pin on the host: a point's bytes and spacing, and the positions past
/// a load's context the body makes each sequence's ledger for. The body makes its slots at the load, so a
/// plan counts them whatever the calls take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointHost {
    pub price: Price,
    pub past: u64,
}

impl CheckpointHost {
    /// The bytes `slots` sequences of `ctx` positions pin, a context the ledger refuses refused by name.
    pub fn bytes(&self, ctx: u64, slots: NonZeroUsize) -> Result<u64, PlacementError> {
        let budget = self.price.budget(ctx.saturating_add(self.past));
        let budget = budget.map_err(|e| PlacementError::Metadata {
            key: "checkpoints".to_owned(),
            detail: format!("at {ctx} positions a sequence: {e}"),
        })?;
        Ok(pinned(slots.get(), budget))
    }
}

/// The card bytes a load of several resident sequences makes beside the stores the plan counts a sequence
/// ([`SeqTerms::slots_of`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotReserve {
    /// Once: the buffers of the pass that runs several sequences' rows together.
    pub pass: u64,
    /// For each sequence past the first: what it holds that no position's reach decides and the first
    /// one's is counted with the prompt batch.
    pub each: u64,
    /// The captured passes the load holds, on a family that bounds them.
    pub graphs: PassGraphs,
}

impl SlotReserve {
    /// The bytes of a load of `slots` sequences: 0 at one.
    #[must_use]
    pub fn bytes(&self, slots: NonZeroUsize) -> u64 {
        match slots.get() as u64 - 1 {
            0 => 0,
            more => self
                .pass
                .saturating_add(self.each.saturating_mul(more))
                .saturating_add(self.graphs.bytes(slots)),
        }
    }
}

/// The captured passes of several sequences a load holds: one for each set of busy sequences, within a bound.
/// The default holds none that a plan counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassGraphs {
    /// The most held at once.
    pub held: u64,
    /// The most sequences one pass runs.
    pub slots: u64,
    /// A pass's nodes at no sequence, and what each adds.
    pub nodes: u64,
    pub nodes_a_slot: u64,
}

impl PassGraphs {
    /// The most nodes of one pass of a load of `slots` sequences.
    #[must_use]
    pub fn most_nodes(&self, slots: NonZeroUsize) -> u64 {
        self.nodes + self.nodes_a_slot * self.slots.min(slots.get() as u64)
    }

    /// The card bytes of the passes a load of `slots` sequences holds: its sets of two busy ones or more, at
    /// most [`PassGraphs::held`], each as large as the largest.
    #[must_use]
    pub fn bytes(&self, slots: NonZeroUsize) -> u64 {
        let n = slots.get() as u64;
        let sets = u32::try_from(n)
            .ok()
            .and_then(|n| 1u64.checked_shl(n))
            .map_or(u64::MAX, |all| all - n - 1);
        sets.min(self.held)
            .saturating_mul(graph_bytes(self.most_nodes(slots)))
    }
}

/// Why a plan was refused.
#[derive(Debug, thiserror::Error)]
pub enum PlaceError {
    /// The placement could not be built.
    #[error("{0}")]
    Placement(#[from] PlacementError),
    /// A machine with an expert tier card: this program hangs no expert tier on its card experts.
    #[error(
        "the machine has the expert tier card {card} (tier {tier}); the program this plan is \
         for hangs no expert tier"
    )]
    Tier {
        /// The tier card's name.
        card: String,
        /// Its index among the machine's tiers.
        tier: usize,
    },
    /// The plan was built and breaks these invariants, every one of them.
    #[error("the plan breaks its invariants: {}", joined(.0))]
    Broken(Vec<Violation>),
    /// A context of no position: no plane, nothing to serve.
    #[error("ctx_max 0: a plan serves at least one position")]
    CtxZero,
    /// A card whose plan leaves less beside it than the prompt batch's buffers
    /// ([`PlanInputs::prompt_reserve`]) take: the dense granules, the cache, context, scratch,
    /// reserves and margin already pass what the card holds less them, so no expert placement
    /// makes room.
    #[error(
        "card {card}: the prompt batch's buffers take {reserve} B, and the plan leaves {left} B \
         beside its dense granules, cache, context, scratch, reserves and margin ({short} B short)"
    )]
    PromptOver {
        /// The card's name.
        card: String,
        /// The bytes the load makes beside the plan's terms.
        reserve: u64,
        /// The bytes the card has left beside the plan's terms.
        left: u64,
        /// `reserve - left`.
        short: u64,
    },
    /// The plan leaves routed experts on the host, and its inputs' pass runs only on a load that
    /// keeps them all on the cards ([`PlanInputs::card_whole`]).
    #[error(
        "the plan leaves {host} B of routed experts on the host, and its prompt pass runs only on a \
         load that keeps every expert on the cards"
    )]
    HostExperts {
        /// The bytes of the routed experts on the host and its NVMe tier.
        host: u64,
    },
    /// The host room cannot hold the host experts, so the plan pages some to the NVMe expert tier.
    /// The body builds its host run without that tier (`HostRun::build`, not the common `host_run`
    /// that attaches it), so the paged experts would load into nothing that serves them.
    #[error(
        "the host need {need} B passes the room, so the plan pages {paged} B of routed experts \
         to the NVMe expert tier{room}, and the {engine} engine serves no NVMe expert tier; free \
         host memory (the room is the host's available bytes, or BLOOMERY_HOST_ROOM where set)"
    )]
    NoNvmeTier {
        /// The routed-expert bytes the plan leaves on the NVMe tier.
        paged: u64,
        /// The host need before any expert is paged ([`HostNeed::bytes`]).
        need: u64,
        /// The room the plan was made at, as the plan names it
        /// ([`placement::HostTotals::room_clause`]).
        room: String,
        /// The engine that serves no such tier.
        engine: &'static str,
    },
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

    /// The host's: a longer context leaves more routed experts to the host, and the body serves no
    /// NVMe tier past it ([`PlaceError::NoNvmeTier`]), so a smaller context is what that refusal
    /// asks for. The host held its need less the bytes it paged. And the card's: a prompt batch
    /// over what the card has left. The common arms ([`PlanRefusal::short`]) read around these,
    /// the NVMe tier's floor over the room among them.
    fn own_short(&self) -> Option<Short> {
        match self {
            Self::NoNvmeTier { paged, need, .. } => Some(Short {
                on: Side::Host,
                need: *need,
                room: need.saturating_sub(*paged),
            }),
            Self::PromptOver { reserve, left, .. } => Some(Short {
                on: Side::Card,
                need: *reserve,
                room: *left,
            }),
            _ => None,
        }
    }
}

impl<H> PlanInputs<H> {
    /// The inputs of a file whose `hp`, roles `model` and description `spec` a family read: what
    /// each trunk layer holds ([`KvLayout::of_visits`]), then the host's room
    /// ([`workstation::host_available_read`]) and the arena's given bytes, a room that cannot be
    /// read refused by name. `engine` is the name the refusals that name one use.
    pub fn new(
        engine: &'static str,
        hp: H,
        model: ModelTensors,
        spec: ModelSpec,
    ) -> Result<PlanInputs<H>, PlacementError> {
        let kv = KvLayout::of_visits(&spec)?;
        let room = workstation::host_available_read().map_err(PlacementError::HostRoom)?;
        let arena = workstation::nvtier_arena_given().map_err(PlacementError::HostRoom)?;
        Ok(PlanInputs {
            hp,
            model,
            spec,
            kv,
            room,
            arena,
            prompt_reserve: 0,
            verify_reserve: 0,
            slot_reserve: SlotReserve::default(),
            prompt_host: 0,
            checkpoints: None,
            card_whole: false,
            tier_reserve: None,
            stream_slot: 0,
            ring: None,
            nvme_tier: false,
            pass_arena: false,
            engine,
            kv_host_page: None,
            room_page: None,
            kv_host_unset: None,
        })
    }

    /// The pages a binary read from the stage card for a plan under the K/V levers
    /// ([`PlanInputs::room_page`], [`PlanInputs::kv_host_page`]).
    #[must_use]
    pub fn room_pages(&self) -> RoomPages {
        RoomPages {
            room: self.room_page,
            kv_host: self.kv_host_page,
        }
    }

    /// `self` for a family whose server backs its rooms as `host` says where `BLOOMERY_KV_HOST` is unset
    /// ([`PlanInputs::kv_default`]).
    #[must_use]
    pub fn with_kv_host_unset(self, host: KvHost) -> PlanInputs<H> {
        PlanInputs {
            kv_host_unset: Some(host),
            ..self
        }
    }

    /// `self` taking the pages `pages` holds where `self` has none, so inputs read again from the
    /// headers plan as the run's inputs did.
    pub fn set_room_pages(&mut self, pages: RoomPages) {
        self.room_page = self.room_page.or(pages.room);
        self.kv_host_page = self.kv_host_page.or(pages.kv_host);
    }

    /// `self` with full-attention GQA layers priced for `kv` (sliding-window layers remain FP16).
    pub fn with_full_kv(mut self, kv: KvPair) -> Result<PlanInputs<H>, PlacementError> {
        self.kv = self.kv.with_full_kv(kv)?;
        Ok(self)
    }

    /// `self` with the caches in the format a server's flags name ([`KvLayout::with_cache_kv`]).
    pub fn with_cache_kv(mut self, kv: KvPair) -> Result<PlanInputs<H>, PlacementError> {
        self.kv = self.kv.with_cache_kv(kv)?;
        Ok(self)
    }

    /// `self` with a load that makes `bytes` of card buffers beside the plan's terms
    /// ([`PlanInputs::prompt_reserve`]).
    #[must_use]
    pub fn with_prompt_reserve(self, bytes: u64) -> PlanInputs<H> {
        PlanInputs {
            prompt_reserve: bytes,
            ..self
        }
    }

    /// `self` with a load that makes a draft's verify in `bytes` of card buffers
    /// ([`PlanInputs::verify_reserve`]), whatever its prompt pass reserves.
    #[must_use]
    pub fn with_verify_reserve(self, bytes: u64) -> PlanInputs<H> {
        PlanInputs {
            verify_reserve: bytes,
            ..self
        }
    }

    /// `self` with a load that makes `bytes` of host memory for its prompt pass
    /// ([`PlanInputs::prompt_host`]).
    #[must_use]
    pub fn with_prompt_host(self, bytes: u64) -> PlanInputs<H> {
        PlanInputs {
            prompt_host: bytes,
            ..self
        }
    }

    /// `self` with a pass that makes `bytes` of card buffers: [`PlanInputs::with_prompt_reserve`]
    /// replaces the reserve, so the ring a streaming load keeps ([`PlanInputs::streaming`]) joins
    /// it after the pass's bytes, its floor counted once.
    #[must_use]
    pub fn with_pass_reserve(self, bytes: u64) -> PlanInputs<H> {
        let ring = self.ring;
        let passed = self.with_prompt_reserve(bytes);
        match ring {
            Some(ring) => passed.streaming(ring),
            None => passed,
        }
    }

    /// `self` with a pass no host expert joins, so its units are not held to the host union's
    /// columns: a plan that leaves a routed expert on the host is refused by name
    /// ([`PlaceError::HostExperts`]).
    #[must_use]
    pub fn card_whole(self) -> PlanInputs<H> {
        PlanInputs {
            card_whole: true,
            ..self
        }
    }

    /// `self` for a load whose prompt calls stream their host experts (`BLOOMERY_XSTREAM=split`):
    /// the prompt reserve grows by the ring's bytes at its floor ([`StreamRing::bytes`]), which the
    /// plan counts as the card's ring term and grows last ([`PlanInputs::plan_with_slots`]), and a
    /// slot of the ring is `ring.slot` bytes ([`PlanInputs::stream_slot`]). A load that does not
    /// stream plans without them; its plan counts no ring term, so a ring set later gets no card
    /// bytes ([`ring_room_of`]) and its start is refused by name.
    #[must_use]
    pub fn streaming(self, ring: StreamRing) -> PlanInputs<H> {
        let reserve = self.prompt_reserve.saturating_add(ring.bytes(ring.floor));
        PlanInputs {
            stream_slot: ring.slot,
            ring: Some(ring),
            ..self.with_prompt_reserve(reserve)
        }
    }

    /// `self` for a body that serves an expert tier card, which makes `bytes` of card buffers
    /// beside [`PlanInputs::prompt_reserve`] on a load with one ([`PlanInputs::tier_reserve`]).
    #[must_use]
    pub fn with_tier_reserve(self, bytes: u64) -> PlanInputs<H> {
        PlanInputs {
            tier_reserve: Some(bytes),
            ..self
        }
    }

    /// `self` for a loader that serves the common host-run NVMe arena, with the same residency
    /// identity and split as the plan. Existing loaders remain non-paging unless they opt in.
    #[must_use]
    pub fn with_nvme_tier(self) -> PlanInputs<H> {
        PlanInputs {
            nvme_tier: true,
            ..self
        }
    }

    /// `self` for a load whose prompt passes read every paged expert once a pass: a plan the NVMe
    /// tier splits takes the split dial's arena, or the arena's floor where the dial gives none
    /// ([`placement::expert_nvme_tier_for_passes`]), when `BLOOMERY_NVTIER_BYTES` is unset, so the
    /// paged ids are read into the arena and not through the file mapping the host share is cached
    /// in, and the step decodes on the same arena the dial gives it. A set lever is taken as it is
    /// (0 pages through the mapping). A plan that pages nothing takes no arena.
    #[must_use]
    pub fn with_pass_arena(self) -> PlanInputs<H> {
        PlanInputs {
            pass_arena: true,
            ..self
        }
    }

    /// `self` with the by-position buffers `rooms` the body holds in rooms
    /// ([`KvLayout::with_rooms`]).
    #[must_use]
    pub fn with_rooms(self, rooms: PosLayout) -> PlanInputs<H> {
        PlanInputs {
            kv: self.kv.with_rooms(rooms),
            ..self
        }
    }

    /// `self` for a body that holds its latent layers' rows and index keys in rooms, `rows` of a
    /// layer's rows read a step ([`KvLayout::with_latent_rooms`]).
    #[must_use]
    pub fn with_latent_rooms(self, rows: u64) -> PlanInputs<H> {
        PlanInputs {
            kv: self.kv.with_latent_rooms(rows),
            ..self
        }
    }

    /// `self` for a family whose body yields host experts to its host K/V's growth
    /// ([`KvLayout::with_host_yields`]).
    #[must_use]
    pub fn with_host_yields(self) -> PlanInputs<H> {
        PlanInputs {
            kv: self.kv.with_host_yields(),
            ..self
        }
    }

    /// `self` with each delta-rule layer's state `lanes` lanes ([`KvLayout::with_lanes`]): the
    /// stores of a load that verifies `lanes` rows a pass.
    #[must_use]
    pub fn with_lanes(self, lanes: NonZeroUsize) -> PlanInputs<H> {
        PlanInputs {
            kv: self.kv.with_lanes(lanes),
            ..self
        }
    }

    /// `self` for a body whose scratch holds `row` bytes a position of the context
    /// ([`KvLayout::with_position_scratch`]): the plan counts them at the context it is fitted to,
    /// beside the machine's flat scratch term.
    #[must_use]
    pub fn with_position_scratch(self, row: u64) -> PlanInputs<H> {
        PlanInputs {
            kv: self.kv.with_position_scratch(row),
            ..self
        }
    }

    /// `self` for a body whose scratch holds `bytes` for each block of `block` positions of the
    /// context ([`KvLayout::with_block_scratch`]): counted at the context the plan is fitted to,
    /// beside the machine's flat scratch term.
    #[must_use]
    pub fn with_block_scratch(self, bytes: u64, block: u64) -> PlanInputs<H> {
        PlanInputs {
            kv: self.kv.with_block_scratch(bytes, block),
            ..self
        }
    }

    /// `self` for a body whose indexer keeps its index keys in f32 ([`KvLayout::with_f32_index_keys`]).
    #[must_use]
    pub fn with_f32_index_keys(self) -> PlanInputs<H> {
        PlanInputs {
            kv: self.kv.with_f32_index_keys(),
            ..self
        }
    }

    /// [`PlanInputs::prompt_batch_bytes`] of a load of `slots` resident sequences: with it what such a
    /// load makes for them ([`PlanInputs::slot_reserve`]).
    ///
    /// # Errors
    /// As [`PlanInputs::prompt_batch_bytes`].
    pub fn slots_batch_bytes(
        &self,
        machine: &Machine,
        slots: NonZeroUsize,
    ) -> Result<u64, PlaceError> {
        let batch = self.prompt_batch_bytes(machine)?;
        Ok(batch.saturating_add(self.slot_reserve.bytes(slots)))
    }

    /// The card bytes the load of `machine` makes beside the plan's terms: the prompt batch's, a
    /// draft's verify's ([`PlanInputs::verify_reserve`]) and a tiered load's more. A machine that
    /// names an expert tier card where the body serves none is refused by name
    /// ([`PlaceError::Tier`]); a reserve-only member is no tier card.
    pub fn prompt_batch_bytes(&self, machine: &Machine) -> Result<u64, PlaceError> {
        let reserve = self.prompt_reserve.saturating_add(self.verify_reserve);
        match (machine.expert_tiers().next(), self.tier_reserve) {
            (Some(card), None) => Err(PlaceError::Tier {
                card: card.name.clone(),
                tier: 0,
            }),
            (Some(_), Some(more)) => Ok(reserve.saturating_add(more)),
            (None, _) => Ok(reserve),
        }
    }

    /// `self`, or — for a file with a feature the engine does not run —
    /// [`PlacementError::Unimplemented`] with every one listed.
    pub fn runnable(self) -> Result<PlanInputs<H>, PlacementError> {
        let missing = self.unimplemented();
        if missing.is_empty() {
            Ok(self)
        } else {
            Err(PlacementError::Unimplemented(missing))
        }
    }

    /// Every feature of the file the engine does not run, as [`coverage::check`] lists them. Empty
    /// for a file the program runs.
    pub fn unimplemented(&self) -> Vec<Unimplemented> {
        coverage::check(&self.spec, &self.model)
    }

    /// The placement of the file on `machine` at `ctx_max` positions under the placement's
    /// `levers`: the expert rule on the layers whose routed stacks the program's rule carries
    /// ([`routed_rule`]), each such
    /// layer's id prefix on the card as far as its budget holds them, the next ids on the expert
    /// tier card of a machine that names one, the rest on the host; refused by name a context of no
    /// position, a machine that hangs an expert tier card where the body serves none
    /// ([`PlanInputs::tier_reserve`]), a context whose stores do not fit the card and a host room
    /// under the host experts' need
    /// ([`PlanInputs::plan_with_slots`]).
    pub fn plan<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
    ) -> Result<Plan<'a>, PlaceError> {
        self.plan_with_slots(machine, ctx_max, levers, NonZeroUsize::MIN)
    }

    /// The placement of a load that serves `slots` resident sequences of `ctx_max` positions each:
    /// every layer's stores counted `slots` times on the card ([`SeqTerms::slots_of`] over
    /// [`PlanInputs::seq_terms`]), refused as [`PlanInputs::plan`] refuses. The card's kv
    /// class is `slots` sequences' stores; what else a load of several makes is its reserve
    /// ([`PlanInputs::slot_reserve`]), in the prompt term.
    ///
    /// The host experts are held to the room the inputs name ([`PlanInputs::room`]): a room under
    /// the host need runs the common NVMe tier split ([`placement::expert_nvme_tier`], which refuses
    /// a room under the tier's floor by name). A plan paging any routed expert is refused
    /// ([`PlaceError::NoNvmeTier`]) unless the loader serves it ([`PlanInputs::with_nvme_tier`]).
    ///
    /// The cards' experts are spread by the reads a token makes of each layer's: a layer a loop runs
    /// twice weighs twice one it runs once ([`PlanLevers::weighing_visits`]), unless the levers name
    /// weights of their own.
    pub fn plan_with_slots<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
        slots: NonZeroUsize,
    ) -> Result<Plan<'a>, PlaceError> {
        if ctx_max == 0 {
            return Err(PlaceError::CtxZero);
        }
        let reserve = self.slots_batch_bytes(machine, slots)?;
        let program = program_of(self.spec.arch)
            .ok_or_else(|| PlacementError::Unimplemented(self.unimplemented()))?;
        let kv = self.seq_terms().slots_of(slots.get() as u64);
        // A load whose rooms the lever backs on the host reads its page: refused by name before
        // any plan term is read.
        let kv_page = match (levers.kv_host, kv.rooms()) {
            (KvHost::Off, _) | (_, None) => None,
            _ => Some(self.kv_host_page_of()?),
        };
        let kv = RoomPadded::new(&kv, machine, self.padded_pages(), levers.kv_host)
            .with_stage_copy(&self.kv);
        let mut plan = placement::plan_routed_reserving(
            &self.model,
            machine,
            ctx_max,
            &kv,
            &levers.weighing_visits(&self.spec),
            routed_rule(program),
            reserve,
        )?;
        // The batch's bytes are reserved out of every card's expert budget above and are a term
        // of the stage card's count, so the card-byte invariant's reading at the load and the
        // first prompt holds them ([`CardTotals::grow_prompt`]).
        // The ring's floor is a part of that reserve and the experts were fitted around it; the
        // ring is the card's ring term, not its prompt term, grown last from the headroom every
        // other term leaves up to the most host experts a routed layer leaves: the one rule
        // ([`plan_ring_last`]).
        if let Some(stage) = plan.cards.first_mut() {
            let floor_bytes = self.ring.map_or(0, |r| r.bytes(r.floor));
            stage.grow_prompt(reserve - floor_bytes);
        }
        if let Some(ring) = self.ring {
            let mut cap = 0;
            for l in 0..self.model.layers {
                if self.model.layer_experts(l) > 0 {
                    cap = cap.max(plan.host_experts(l)?);
                }
            }
            let margin = machine.cards.first().map_or(0, |c| c.margin_bytes);
            let room = plan.cards[0].headroom_bytes - i128::from(margin);
            let room = u64::try_from(room).unwrap_or(0);
            if let Some((half, bytes)) = plan_ring_last(room, (ring.floor, cap), |h| ring.bytes(h))
            {
                plan.cards[0].grow_ring(bytes, half);
            }
        }
        // The host-backed rooms' pages the plan sends to the host (`spill`: those past the floor,
        // `all`: every page) count against the host room before the NVMe tier's split reads it.
        if plan.kv_host != KvHost::Off
            && let Some((rooms, page)) = kv.rooms().zip(kv_page)
        {
            let bytes = kv_host_room(rooms, ctx_max, plan.kv_floor, plan.kv_host, page);
            let at_floor = plan.kv_floor.map_or(bytes, |f| {
                kv_host_room(rooms, f.min(ctx_max), Some(f), plan.kv_host, page)
            });
            plan.kv_host_planes(bytes, at_floor)?;
        }
        let points = self
            .checkpoints
            .map_or(Ok(0), |c| c.bytes(ctx_max, slots))?;
        let held = self.prompt_host.saturating_add(points);
        if held > 0 {
            plan.host_prompt_at_load(held);
        }
        let need = HostNeed::of(&plan, 0).bytes();
        let room = plan.plan_at(&self.room);
        match self.arena {
            None if self.pass_arena => placement::expert_nvme_tier_for_passes(&mut plan, room)?,
            given => placement::expert_nvme_tier(&mut plan, room, given)?,
        }
        if plan.host.nvme_expert_bytes > 0 && !self.nvme_tier {
            return Err(PlaceError::NoNvmeTier {
                paged: plan.host.nvme_expert_bytes,
                need,
                room: plan.host.room_clause(),
                engine: self.engine,
            });
        }
        if self.card_whole {
            let host = plan.host.expert_bytes + plan.host.nvme_expert_bytes;
            if host > 0 {
                return Err(PlaceError::HostExperts { host });
            }
        }
        let plan = checked_beside(plan, reserve).map_err(PlaceError::Broken)?;
        for (card, totals) in machine.cards.iter().zip(&plan.cards) {
            let limit = plan.usable_bytes(card).saturating_sub(card.margin_bytes);
            refuse_reserve(
                card,
                totals.bytes_beside_prompt(),
                limit,
                reserve,
                |card, reserve, left, short| PlaceError::PromptOver {
                    card,
                    reserve,
                    left,
                    short,
                },
            )?;
        }
        Ok(plan)
    }

    /// Whether `plan` stands at a floor whose rooms have only the card to grow on: a family whose server
    /// keeps them there ([`PlanInputs::with_kv_host_unset`]), with no host backing set.
    #[must_use]
    pub fn grows_on_card(&self, plan: &Plan<'_>) -> bool {
        self.kv_host_unset == Some(KvHost::Off)
            && plan.kv_host == KvHost::Off
            && plan.kv_floor.is_some()
    }

    /// Whether a load of `plan` under the residency `word` reaches the context it was planned for
    /// ([`elastic::grows`]), asked where its rooms have only the card ([`PlanInputs::grows_on_card`]): past
    /// the floor they take experts' bytes, which the plan alone does not promise.
    ///
    /// # Errors
    /// [`PlacementError::CardGrowth`] where it does not.
    pub fn grows(
        &self,
        plan: &Plan<'_>,
        slots: NonZeroUsize,
        word: &str,
    ) -> Result<(), PlacementError> {
        if !self.grows_on_card(plan) {
            return Ok(());
        }
        let kv = self.seq_terms().slots_of(slots.get() as u64);
        let kv = RoomPadded::new(&kv, plan.machine, self.padded_pages(), plan.kv_host);
        for card in 0..plan.machine.cards.len() {
            let whole = plan.stores_counted_at(card, &kv, plan.ctx_max);
            let held = plan.stores_counted(card, &kv);
            let past = whole.unwrap_or(0).saturating_sub(held.unwrap_or(0));
            elastic::grows(plan, card, past, word)?;
        }
        Ok(())
    }

    /// The plan a server loads where `levers` gave it `plan`: `plan` itself where the load reaches its
    /// context under the residency `word` ([`PlanInputs::grows`]); else the same context laid out whole at
    /// the start ([`PlanLevers::whole`]), where the user `set` it or the load runs no machine that could
    /// free a byte later.
    ///
    /// # Errors
    /// [`PlacementError::CardGrowth`] for a context nobody set under a machine that runs, which a server
    /// then fits under it, and the whole plan's own refusal.
    pub fn served<'a>(
        &'a self,
        plan: Plan<'a>,
        (levers, slots): (&PlanLevers, NonZeroUsize),
        set: bool,
        word: &str,
    ) -> Result<Plan<'a>, PlaceError> {
        let Err(short) = self.grows(&plan, slots, word) else {
            return Ok(plan);
        };
        let runs = bloomery_levers::residency_word_least_fewest(word).is_some();
        if runs && !set {
            return Err(short.into());
        }
        self.plan_with_slots(plan.machine, plan.ctx_max, &levers.whole(), slots)
    }

    /// The by-position buffers the body holds in rooms, `None` for a layout that declares none
    /// ([`KvBytes::rooms`]).
    #[must_use]
    pub fn rooms(&self) -> Option<&PosLayout> {
        self.kv.rooms()
    }

    /// What a server takes for the K/V levers it leaves unset ([`KvDefault::of`]): the common
    /// server default where the body holds its stores in rooms, its backing the family's own where it
    /// names one ([`PlanInputs::with_kv_host_unset`]), none where it declares none.
    #[must_use]
    pub fn kv_default(&self) -> Option<KvDefault> {
        let common = KvDefault::of(&self.kv)?;
        Some(KvDefault {
            host: self.kv_host_unset.unwrap_or(common.host),
            ..common
        })
    }

    /// The placement's levers of a binary's one parse for a server of this file
    /// ([`PlanLevers::from_levers`]), the K/V levers it leaves unset resolved by
    /// [`PlanInputs::resolve_kv`]: every seat of a body in rooms plans under the same default.
    pub fn plan_levers(
        &self,
        levers: &bloomery_levers::Levers,
    ) -> Result<PlanLevers, PlacementError> {
        let host = levers.kv_host_set().and_then(KvHost::parse);
        Ok(self.resolve_kv(
            PlanLevers::from_levers(levers)?,
            levers.kv_floor_set(),
            host,
        ))
    }

    /// `plan` with its K/V levers resolved against this file's default ([`PlanInputs::kv_default`],
    /// [`PlanLevers::resolve_kv`]): a floor or host word left unset is the server default's where
    /// the body holds its stores in rooms. A body that declares none keeps `plan` as it is, since
    /// a floor or a host backing it was handed would be refused by name.
    #[must_use]
    pub fn resolve_kv(&self, plan: PlanLevers, floor: KvFloor, host: Option<KvHost>) -> PlanLevers {
        match self.kv_default() {
            Some(default) => plan.resolve_kv(floor, host, default),
            None => plan,
        }
    }

    /// The engine the refusals that name one name.
    #[must_use]
    pub fn engine(&self) -> &'static str {
        self.engine
    }

    /// The page a host-capable room takes, refused by name where a plan under `spill` or `all`
    /// has none ([`PlanInputs::kv_host_page`]).
    fn kv_host_page_of(&self) -> Result<u64, PlacementError> {
        self.kv_host_page.ok_or_else(|| PlacementError::Metadata {
            key: "BLOOMERY_KV_HOST".to_owned(),
            detail: "the page a host-capable room takes was not read; a binary that plans under \
                     the lever reads it once (gpu's host_page) and sets PlanInputs::kv_host_page"
                .to_owned(),
        })
    }

    /// What one resident sequence of a load of the file holds on its card ([`SeqTerms`]).
    #[must_use]
    pub fn seq_terms(&self) -> SeqTerms<'_> {
        self.kv.seq_terms()
    }

    /// The pages the plan rounds the rooms at: the card's, and the host-capable room's where the
    /// lever backs one ([`PlanInputs::room_page`], [`PlanInputs::kv_host_page`]); `None` where the
    /// plan counts no rounding.
    fn padded_pages(&self) -> Option<(u64, Option<u64>)> {
        self.room_page.map(|card| (card, self.kv_host_page))
    }

    /// The KV-class bytes `plan` counts on stage card `card` for one sequence of this file's
    /// stores: the planner's own rule ([`Plan::stores_counted`]) over the stores' layout with the
    /// page rounding the plan carries, read at the plan's cap, floor and host backing. A body that
    /// loads one sequence's stores holds the plan's count against this, which is the stores' exact
    /// bytes only where the plan counts neither a floor nor a rounding. `None` for a plan with no
    /// such stage card.
    #[must_use]
    pub fn stores_counted(&self, plan: &Plan<'_>, card: usize) -> Option<u64> {
        self.stores_counted_slots(plan, card, NonZeroUsize::MIN)
    }

    /// [`PlanInputs::stores_counted`] for `slots` resident sequences.
    pub fn stores_counted_slots(
        &self,
        plan: &Plan<'_>,
        card: usize,
        slots: NonZeroUsize,
    ) -> Option<u64> {
        let kv = self.seq_terms().slots_of(slots.get() as u64);
        let kv = RoomPadded::new(&kv, plan.machine, self.padded_pages(), plan.kv_host);
        plan.stores_counted(card, &kv)
    }
}

/// `kv` with the page rounding of its rooms counted on the card that holds each layer: a layer's
/// buffers rounded to whole pages ([`room_padding`] over that layer, at the cap) join its bytes,
/// and the device's spare page(s) join the first room-holding layer of each stage card, so every
/// card holding a room counts its own rounding and one spare. `pages` is `(card page, host
/// page)`; `None`, nothing is added and the plan reads `kv` as it is.
struct RoomPadded<'a> {
    kv: &'a dyn KvBytes,
    pages: Option<(u64, Option<u64>)>,
    host: KvHost,
    /// The layers that carry their card's spare pages: each stage card's first layer whose
    /// rooms hold a buffer.
    spare_on: Vec<usize>,
    /// The layout whose prompt pass copies a layer's rows to the card ([`RoomPadded::with_stage_copy`]).
    copied: Option<&'a KvLayout>,
}

impl<'a> RoomPadded<'a> {
    fn new(
        kv: &'a dyn KvBytes,
        machine: &Machine,
        pages: Option<(u64, Option<u64>)>,
        host: KvHost,
    ) -> RoomPadded<'a> {
        let spare_on = kv.rooms().map_or_else(Vec::new, |rooms| {
            machine
                .cards
                .iter()
                .filter_map(|c| c.layers.clone().find(|&l| !rooms.buffers(l).is_empty()))
                .collect()
        });
        RoomPadded {
            kv,
            pages,
            host,
            spare_on,
            copied: None,
        }
    }

    /// The stage's position rows with the card copy a prompt pass of `kv`'s body reads a layer from
    /// ([`KvLayout::stage_copy_bytes`]), which a load that keeps every page on the card makes none of.
    fn with_stage_copy(self, kv: &'a KvLayout) -> RoomPadded<'a> {
        RoomPadded {
            copied: (self.host != KvHost::Off).then_some(kv),
            ..self
        }
    }

    /// `layer`'s rounding at `ctx_max` positions, with its card's spare pages where it carries
    /// them; `u64::MAX` past u64 (a term no card holds).
    fn padding(&self, layer: usize, ctx_max: u64) -> u64 {
        let Some((pages, rooms)) = self.pages.zip(self.kv.rooms()) else {
            return 0;
        };
        let spare = if self.spare_on.contains(&layer) {
            room_spare(pages, self.host)
        } else {
            Some(0)
        };
        layer_padding(rooms, layer, ctx_max, pages, self.host)
            .zip(spare)
            .and_then(|(own, spare)| own.checked_add(spare))
            .unwrap_or(u64::MAX)
    }
}

impl KvBytes for RoomPadded<'_> {
    fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
        self.kv
            .layer_bytes(layer, ctx_max)
            .saturating_add(self.padding(layer, ctx_max))
    }

    fn rooms(&self) -> Option<&PosLayout> {
        self.kv.rooms()
    }

    fn shadow_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
        self.kv.shadow_bytes(layer, ctx_max)
    }

    fn stage_position_bytes(&self, ctx_max: u64) -> u64 {
        let copy = self.copied.map_or(0, |kv| kv.stage_copy_bytes(ctx_max));
        self.kv.stage_position_bytes(ctx_max).saturating_add(copy)
    }

    fn host_yields(&self) -> bool {
        self.kv.host_yields()
    }
}

/// The activation form the dense site of tensor `name` reads, by its type in the description.
///
/// # Errors
/// A name the description does not hold, or a type no dense projection reads, by the name.
pub fn site_reads(model: &ModelTensors, name: &str) -> Result<kernels::SiteAct, PlacementError> {
    let refuse = |detail: String| PlacementError::Tensor {
        name: name.to_string(),
        detail,
    };
    let tensor = model
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| refuse("is not in the description".to_string()))?;
    kernels::dense(tensor.ty)
        .map(|site| site.reads())
        .ok_or_else(|| refuse(format!("type {:?} has no dense projection site", tensor.ty)))
}

/// The common routed and shared block's batch over `rows` rows of the file `spec` and `model`
/// describe: the widest of its routed blocks and of its dense ones, the wide forms their
/// projections read by their types, and the card leg's chunk scratch in the down forms the
/// architecture's rule admits, which a load reserves whenever a card serves routed experts.
/// `router_logits` is the body's: whether its router keeps the rows' logits beside the scores.
///
/// # Errors
/// A routed layer without a shared expert, a tensor no dense site reads, or an architecture no
/// program places, by name.
pub fn routed_batch(
    spec: &ModelSpec,
    model: &ModelTensors,
    rows: u64,
    router_logits: bool,
) -> Result<RoutedBatch, PlacementError> {
    let program = program_of(spec.arch).ok_or_else(|| PlacementError::Metadata {
        key: "general.architecture".to_string(),
        detail: format!(
            "{} has no program a prompt batch is priced for",
            spec.arch.name()
        ),
    })?;
    let hidden = u64::from(spec.hidden);
    let empty = WideBlock {
        hidden,
        ff: 0,
        input: WideForms::default(),
        down: WideForms::default(),
    };
    let (mut shared, mut dense) = (empty, empty);
    let widen = |block: &mut WideBlock, ff: u32, names: [String; 3]| {
        let [gate, up, down] = names;
        block.ff = block.ff.max(u64::from(ff));
        block.input = block
            .input
            .with(site_reads(model, &gate)?)
            .with(site_reads(model, &up)?);
        block.down = block.down.with(site_reads(model, &down)?);
        Ok::<(), PlacementError>(())
    };
    let (mut experts, mut used, mut expert_ff) = (0, 0, 0);
    for (l, layer) in spec.layers.iter().enumerate() {
        match &layer.ffn {
            Ffn::Dense { ff, .. } => widen(
                &mut dense,
                *ff,
                [names::ffn_gate(l), names::ffn_up(l), names::ffn_down(l)],
            )?,
            Ffn::Moe(moe) => {
                experts = experts.max(u64::from(moe.experts));
                used = used.max(u64::from(moe.top_k));
                expert_ff = expert_ff.max(u64::from(moe.expert_ff));
                let sh = moe
                    .shared
                    .as_ref()
                    .ok_or_else(|| PlacementError::Metadata {
                        key: format!("layer {l} shared block"),
                        detail: "is absent; the batch is a routed block beside a shared expert"
                            .to_string(),
                    })?;
                widen(
                    &mut shared,
                    sh.ff,
                    [
                        names::ffn_gate_shexp(l),
                        names::ffn_up_shexp(l),
                        names::ffn_down_shexp(l),
                    ],
                )?;
            }
        }
    }
    Ok(RoutedBatch {
        hidden,
        experts,
        used,
        shared,
        dense: (dense.ff > 0).then_some(dense),
        card: Some(TierLegScratch {
            n_embd: hidden,
            ff: expert_ff,
            n_used: used,
            chunk: rows,
            downs: leg_down_forms(program, model),
            input_scales: false,
        }),
        tiered: false,
        router_logits,
    })
}

/// What card `card` of `plan` leaves past its terms for the buffers a load makes beside them: its
/// usable bytes less its margin and [`bytes_beside_prompt`](crate::placement::CardTotals::bytes_beside_prompt), 0 for a card the terms fill or a plan with no
/// card `card`. The room term a prompt reserve is fitted under ([`PlaceError::PromptOver`]'s
/// `left`).
#[must_use]
pub fn reserve_room(plan: &Plan<'_>, card: usize) -> u64 {
    match (plan.machine.cards.get(card), plan.cards.get(card)) {
        (Some(c), Some(totals)) => plan
            .usable_bytes(c)
            .saturating_sub(c.margin_bytes)
            .saturating_sub(totals.bytes_beside_prompt()),
        _ => 0,
    }
}

/// The prompt batch's `reserve` beside `total` bytes of a plan's terms on `card`, `limit` its
/// usable bytes less its margin: refused by name when the terms fit alone and the reserve does not
/// fit beside them (terms past the limit are the plan's own violation). `over` is the family's
/// own refusal of those bytes: the rule is one, the variant each family names is its own (a
/// family's prompt batch's front and another's prompt batch's reserve are named apart).
pub(crate) fn refuse_reserve<E>(
    card: &Card,
    total: u64,
    limit: u64,
    reserve: u64,
    over: impl FnOnce(String, u64, u64, u64) -> E,
) -> Result<(), E> {
    match limit.checked_sub(total) {
        Some(left) if reserve > left => Err(over(card.name.clone(), reserve, left, reserve - left)),
        _ => Ok(()),
    }
}

/// The values of a latent layer's cached row: the latent, which a storage format may quantize, and
/// the key values beside it, which stay f16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LatentRow {
    latent: u64,
    beside: u64,
}

impl LatentRow {
    /// The row of `a`.
    fn of(a: &Latent) -> LatentRow {
        LatentRow {
            latent: u64::from(a.latent),
            beside: u64::from(a.pe),
        }
    }

    /// The row's bytes with the latent in `fmt`; `None` for a latent `fmt` has no whole blocks of.
    fn bytes(self, fmt: KvSideFmt) -> Option<u64> {
        let beside = self.beside * stores::F16_BYTES;
        match fmt {
            KvSideFmt::F16 => Some(self.latent * stores::F16_BYTES + beside),
            fmt => fmt.row_bytes(self.latent)?.checked_add(beside),
        }
    }

    /// The row's bytes in f16, which every latent width holds.
    fn f16_bytes(self) -> u64 {
        (self.latent + self.beside) * stores::F16_BYTES
    }
}

/// What one trunk layer holds per sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hold {
    /// A GQA layer: K and V of `row` bytes a position, over its `window` positions when it has one,
    /// and `index` bytes of index key a position over every position (0: the layer selects nothing).
    /// A latent layer: its cached row of `row` bytes a position and `index` bytes of index key a
    /// position (0: the layer's indexer writes none of its own) or `pooled` bytes a pool of
    /// positions, over every position; or, selecting nothing, its rows over its `window`.
    Attention {
        row: u64,
        /// `(kv_heads, head_dim, value_dim)` for a GQA layer (`None` for latent layers), allowing
        /// [`KvLayout::with_full_kv`] to re-price full-attention GQA layers cleanly without
        /// re-reading the model spec.
        gqa: Option<(u64, u64, u64)>,
        /// The row's values for a latent layer (`None` for GQA layers), for
        /// [`KvLayout::with_latent_kv`] to re-price.
        latent: Option<LatentRow>,
        index: u64,
        pooled: Pooled,
        window: Option<u64>,
    },
    /// A latent layer a loop runs more than once, its later passes attending the first pass's rows
    /// beside a window of their own ([`models::LoopSpec::later_window`]): one tensor of `row` bytes
    /// a row, a row a position for the first pass and behind them a ring for each of the `later`
    /// passes past it ([`stores::later_rows`] over `window`), and `index` bytes of index key a
    /// position, which the first pass alone writes.
    Banks {
        row: u64,
        latent: LatentRow,
        index: u64,
        window: u64,
        later: u64,
    },
    /// A latent layer that reads the rows another layer wrote ([`Source::From`]): no cached row of
    /// its own, and `index` bytes of index key a position when its indexer writes keys of its own.
    Reader { index: u64 },
    /// A latent layer that compresses its rows ([`compressed_hold`]): a ring of `window` rows of
    /// `row` bytes of its own (the whole ring whatever the context: a position sits at slot
    /// `position % window`, so the body makes every slot at the load), one pooled row of `row`
    /// bytes every `ratio` positions over every position (the open pool counted whole), and its
    /// compressor's pooling state of `state` bytes whatever the context.
    Compressed {
        row: u64,
        window: u64,
        ratio: u64,
        state: u64,
    },
    /// A delta-rule layer: its first state lane and conv ring (`fixed` bytes), and the lanes'
    /// stamps and the lanes past the first over `v_heads` heads of `d × d` f32, whatever the
    /// context.
    State {
        fixed: u64,
        v_heads: usize,
        d: usize,
    },
    /// A relative-position bias layer: its `visits` visits' stores, each its K and V of `row`
    /// bytes a position over its `window` positions when it has one and its short-conv state of
    /// `conv` bytes, whatever the context — the visits one where no loop runs, the loop's `passes`
    /// inside its core, sharing the stored layer's weights ([`KvLayout::of_visits`]).
    RelBias {
        row: u64,
        window: Option<u64>,
        conv: u64,
        visits: u64,
    },
    /// A layer with no token mixer.
    Nothing,
}

/// One file's per-layer stores, read off its description. A full GQA layer holds a plane of every
/// position. A window layer holds that plane under [`Rows::Plane`], and
/// [`runtime::stores::ring_rows`] rows under [`Rows::Ring`]; each row is the layer's key heads' key
/// and value rows in f16. A GQA layer that selects blocks ([`Selector::BlockMax`]) attends every
/// position it holds (it has no window) and keeps, beside its planes, one f16 index key of the
/// selector's `d` values for every position. A latent layer holds one f16 row of the latent and
/// the key values beside it for every position, none when another layer wrote the rows it reads
/// ([`Source::From`]), and, when its indexer projects keys of its own ([`Selector::StreamTopK`]
/// over [`IndexKeys::FromInput`]), one f16 index key of the selector's `d` values for every
/// position, which a layer that reads another's keys does not keep; under the gated token pool
/// ([`Selector::TokenPool`]) one f16 key and one f32 score a pool of positions instead. A latent
/// layer over a window that selects nothing holds its rows as a GQA window layer does. A latent
/// layer that compresses holds its last `window` rows on a ring of its own, whatever the row
/// choice (its body keeps no plane of raw rows), one pooled row every `ratio` positions and its
/// compressor's state. A delta-rule layer holds a
/// state of `v_heads` heads of `d × d` f32 in each of its stamped lanes, and the conv ring
/// (`runtime::stores::recurrent_bytes`, `delta_lane_bytes`): one lane, or the lanes of a load that
/// verifies ([`KvLayout::with_lanes`]). A latent layer inside a loop whose later passes read the
/// first pass's rows ([`models::LoopSpec::later_window`]) holds the first pass's rows and index keys
/// as above and one short ring of rows a later pass ([`KvLayout::of_visits`]).
#[derive(Clone, Debug)]
pub struct KvLayout {
    /// Per trunk layer.
    holds: Vec<Hold>,
    /// Which row count a window layer uses.
    rows: Rows,
    /// The rope rows the body copies to its card, in bytes a position: one table of `dims` f32
    /// values a position for each distinct rope (base and dims) the rotating layers turn by.
    rope_row: u64,
    /// The block selector's sink row, in bytes a position: the index head kernel appends a value
    /// row beside each index key, to a plane of the widest selector's key nothing reads and every
    /// selecting layer shares; 0 for a trunk that selects nothing.
    sink_row: u64,
    /// The bytes a position of the context adds to the stage's scratch, beside the rows above: a
    /// body's scratch sized by the context, one copy whatever the resident sequences
    /// ([`KvLayout::with_position_scratch`]); 0 for a body whose scratch holds none.
    scratch_row: u64,
    /// The bytes a block of positions adds to the stage's scratch, and the positions a block
    /// holds ([`KvLayout::with_block_scratch`]): a buffer sized a block, rounded up, over the
    /// context; `(0, 1)` for a body whose scratch holds none.
    scratch_block: (u64, u64),
    /// The by-position buffers the body holds in rooms ([`KvLayout::with_rooms`]); none for a body
    /// whose stores are plain buffers.
    rooms: Option<PosLayout>,
    /// The lanes of a delta-rule layer's state.
    lanes: NonZeroUsize,
    /// Whether the family's body yields host experts to its host-backed rooms' growth
    /// ([`KvLayout::with_host_yields`]).
    host_yields: bool,
    /// Storage format of full-attention GQA layers (`window == None`); sliding-window layers stay
    /// in lossless FP16.
    full_kv: KvPair,
    /// Storage format of the latent layers' rows [`KvLayout::with_latent_kv`] prices.
    latent_kv: KvSideFmt,
    /// For a body that holds its latent rows in rooms, the rows of one a step's list names
    /// ([`KvLayout::with_latent_rooms`]); `rooms` is then read off the layers and follows them.
    latent_rooms: Option<u64>,
    /// The rows the body's widest launch appends, which the rings of a loop's later passes keep
    /// room for beside their window ([`KvLayout::with_pass_rows`]).
    pass_rows: u64,
}

impl KvLayout {
    /// The layout of the trunk layers `mixers` name, window layers on the ring; a mixer whose store
    /// this owner does not size (a Mamba-2 layer, a latent layer that compresses otherwise than
    /// [`compressed_hold`] sizes, that windows beside a selector or another layer's rows, or whose
    /// selector is not the stream top-k over keys of the layer input or the gated token pool, a GQA
    /// layer with a selector other than the block selector or with a window beside it) is refused
    /// by name with its layer.
    pub fn of<'a>(mixers: impl IntoIterator<Item = &'a Mixer>) -> Result<KvLayout, PlacementError> {
        let mut holds = Vec::new();
        let mut ropes: Vec<(u32, u32)> = Vec::new();
        let mut sink_row = 0;
        for (layer, mixer) in mixers.into_iter().enumerate() {
            holds.push(hold_of(layer, mixer, &mut ropes, &mut sink_row)?);
        }
        Ok(built(holds, ropes, sink_row))
    }

    /// The layout of `spec`'s trunk over its layer visits ([`models::visits`]): every stored
    /// layer's own stores where no loop runs, and a looped core's visits each its own — a
    /// relative-position bias layer holding one K and V plane (or ring, over its window) and one
    /// short-conv state a visit, its visits the loop's passes inside the core and one outside it,
    /// the state the trunk's widest layer's channels ([`conv_state_bytes`]: the reference keeps one
    /// recurrent state buffer a cache slot, its channels the widest layer's,
    /// src/models/inkling2.cpp:70-87). A latent layer of the core whose later passes read the first
    /// pass's rows ([`models::LoopSpec::later_window`]) holds one tensor: the first pass's row a
    /// position, and behind them a ring of [`stores::later_rows`] rows a later pass, its index keys
    /// the first pass's alone. A layer a loop runs once is [`KvLayout::of`]'s, and any other mixer a
    /// loop runs again is refused by name: what its passes keep is not named here. The plan reads a
    /// layer's visits' stores at its stored index, beside the weights it holds once. The conv state
    /// counts the reach alone: `taps − 1` rows a visit.
    ///
    /// # Errors
    ///
    /// A layer whose stores [`KvLayout::of`] does not size, or whose later passes' this does not, by
    /// layer.
    pub fn of_visits(spec: &ModelSpec) -> Result<KvLayout, PlacementError> {
        KvLayout::of_visits_with_pass(spec, None)
    }

    /// [`KvLayout::of_visits`] with the conv state counted at the ring a body builds for a verify
    /// window of `pass` rows where one is given: `taps − 1 + pass` rows a visit
    /// ([`stores::conv_ring_bytes_for`], the arithmetic the card body sizes its ring by); `None` is
    /// [`KvLayout::of_visits`]'s count.
    ///
    /// # Errors
    ///
    /// As [`KvLayout::of_visits`].
    pub fn of_visits_with_pass(
        spec: &ModelSpec,
        pass: Option<usize>,
    ) -> Result<KvLayout, PlacementError> {
        let conv = conv_state_bytes(spec, pass);
        let mut holds = Vec::with_capacity(spec.layers.len());
        let mut ropes: Vec<(u32, u32)> = Vec::new();
        let mut sink_row = 0;
        for (layer, l) in spec.layers.iter().enumerate() {
            holds.push(match &l.mixer {
                Mixer::RelBias(a) => Hold::RelBias {
                    row: u64::from(a.kv_heads) * 2 * u64::from(a.head_dim) * stores::F16_BYTES,
                    window: a.window.map(u64::from),
                    conv,
                    visits: u64::from(spec.passes_of(layer)),
                },
                other => {
                    let once = hold_of(layer, other, &mut ropes, &mut sink_row)?;
                    match (spec.passes_of(layer), spec.loop_) {
                        (2.., Some(loop_)) => looped_hold(layer, once, loop_)?,
                        _ => once,
                    }
                }
            });
        }
        Ok(built(holds, ropes, sink_row))
    }

    /// The same layout with the window layers on `rows`.
    #[must_use]
    pub fn with_rows(self, rows: Rows) -> KvLayout {
        KvLayout { rows, ..self }
    }

    /// The same layout with `row` bytes a position of the context in the stage's scratch: the
    /// body's buffers that grow with the context (the indexer's scores rows), which the plan's
    /// flat scratch term cannot hold at the context the plan is fitted to. The plan counts them
    /// with the stage's position rows ([`KvBytes::stage_position_bytes`]): on the card that runs
    /// layer 0, at the plan's context, one copy shared by every resident sequence, as the body makes
    /// them. The family that makes the buffers owns the formula of `row`, and its body holds its
    /// allocation to the same figure.
    #[must_use]
    pub fn with_position_scratch(self, row: u64) -> KvLayout {
        KvLayout {
            scratch_row: row,
            ..self
        }
    }

    /// The same layout with `bytes` in the stage's scratch for each block of `block` positions
    /// of the context, the last block counted whole: the body's buffers sized a block a row
    /// (the selection's block scores), which are not a whole number of bytes a position. Counted as
    /// [`KvLayout::with_position_scratch`]'s are, on the stage's position rows at the plan's
    /// context, one copy whatever the slots; the family that makes the buffers owns the formula of
    /// `bytes` and its body holds its allocation to the same figure. A `block` of 0 is read as 1.
    #[must_use]
    pub fn with_block_scratch(self, bytes: u64, block: u64) -> KvLayout {
        KvLayout {
            scratch_block: (bytes, block.max(1)),
            ..self
        }
    }

    /// The same layout with every full-attention GQA layer (`window.is_none()`) sized for `kv`;
    /// sliding-window layers stay in lossless FP16 (their fixed rings are tiny relative to full
    /// planes). Refused by name if a full GQA layer's head or value width is not a multiple of the
    /// quantization block size (`32`).
    pub fn with_full_kv(self, kv: KvPair) -> Result<KvLayout, PlacementError> {
        let mut holds = self.holds;
        for (layer, hold) in holds.iter_mut().enumerate() {
            if let Hold::Attention {
                row,
                gqa: Some((kv_heads, head_dim, value_dim)),
                window: None,
                ..
            } = hold
            {
                *row = kv
                    .position_bytes(*kv_heads, *head_dim, *value_dim)
                    .ok_or_else(|| PlacementError::Metadata {
                        key: format!("layer {layer} kv format {kv}"),
                        detail: format!(
                            "head_dim={head_dim} / value_dim={value_dim} is not compatible with \
                             block-32 quantized KV format {kv}"
                        ),
                    })?;
            }
        }
        Ok(KvLayout {
            holds,
            full_kv: kv,
            ..self
        })
    }

    /// The same layout with every latent layer's rows in `fmt`, the latent quantized and the key
    /// values beside it (the rope part) f16, a loop's later rings in the same tensor's format;
    /// index keys and pools are as before, and a latent layer over a window keeps its f16 ring, as
    /// a GQA window layer does. Refused by name for a latent `fmt` has no whole blocks of.
    pub fn with_latent_kv(self, fmt: KvSideFmt) -> Result<KvLayout, PlacementError> {
        let mut holds = self.holds;
        for (layer, hold) in holds.iter_mut().enumerate() {
            let (Hold::Attention {
                row,
                latent: Some(latent),
                window: None,
                ..
            }
            | Hold::Banks { row, latent, .. }) = hold
            else {
                continue;
            };
            *row = latent.bytes(fmt).ok_or_else(|| PlacementError::Metadata {
                key: format!("layer {layer} kv format {}", fmt.name()),
                detail: format!(
                    "a latent of {} values is not whole blocks of the format",
                    latent.latent
                ),
            })?;
        }
        Ok(KvLayout {
            holds,
            latent_kv: fmt,
            ..self
        }
        .redeclared())
    }

    /// The same layout with every layer that keeps every position in the format a server's
    /// `--cache-type-k` and `--cache-type-v` name: the GQA layers in `kv`
    /// ([`KvLayout::with_full_kv`]) and the latent ones, whose one row is K and V both, in its one
    /// form ([`KvLayout::with_latent_kv`]). Refused by name as those refuse, and for two forms over
    /// a trunk with such a latent layer.
    pub fn with_cache_kv(self, kv: KvPair) -> Result<KvLayout, PlacementError> {
        let latent = self.holds.iter().position(|h| {
            matches!(
                h,
                Hold::Attention {
                    latent: Some(_),
                    window: None,
                    ..
                } | Hold::Banks { .. }
            )
        });
        let full = self.with_full_kv(kv)?;
        match latent {
            None => Ok(full),
            Some(_) if kv.k == kv.v => full.with_latent_kv(kv.k),
            Some(layer) => Err(PlacementError::Metadata {
                key: format!("layer {layer} kv format {kv}"),
                detail: "a latent row is the keys and the values in one, so --cache-type-k and \
                         --cache-type-v name one format"
                    .to_owned(),
            }),
        }
    }

    /// Storage format of the latent layers' rows (`KvSideFmt::F16` by default), the value the body
    /// that holds them appends and reads by.
    #[must_use]
    pub const fn latent_kv(&self) -> KvSideFmt {
        self.latent_kv
    }

    /// The same layout for a body whose widest launch appends `batch` rows, which the rings of a
    /// loop's later passes hold beside their window ([`stores::later_rows`]); without it a prompt
    /// batch's rows ([`stores::PROMPT_BATCH`]).
    #[must_use]
    pub fn with_pass_rows(self, batch: NonZeroU64) -> KvLayout {
        KvLayout {
            pass_rows: batch.get(),
            ..self
        }
        .redeclared()
    }

    /// Storage format of full-attention GQA layers (`KvPair::F16` by default).
    #[must_use]
    pub const fn full_kv(&self) -> KvPair {
        self.full_kv
    }

    /// The same layout with every index key a position at f32 where the stores size it at f16: a
    /// body whose indexer keeps its keys at full width (the lightning indexer's scores read f32
    /// keys). Only the index bytes of the layers that own keys change, to twice, whether the layer
    /// owns its rows or reads another's; rows, pools, rings and states are as before.
    #[must_use]
    pub fn with_f32_index_keys(self) -> KvLayout {
        let wide = |index: u64| index / stores::F16_BYTES * stores::F32_BYTES;
        let holds = self
            .holds
            .into_iter()
            .map(|hold| match hold {
                Hold::Attention {
                    row,
                    gqa,
                    latent,
                    index,
                    pooled,
                    window,
                } => Hold::Attention {
                    row,
                    gqa,
                    latent,
                    index: wide(index),
                    pooled,
                    window,
                },
                Hold::Banks {
                    row,
                    latent,
                    index,
                    window,
                    later,
                } => Hold::Banks {
                    row,
                    latent,
                    index: wide(index),
                    window,
                    later,
                },
                Hold::Reader { index } => Hold::Reader { index: wide(index) },
                other => other,
            })
            .collect();
        KvLayout { holds, ..self }.redeclared()
    }

    /// The same layout for a body that holds its latent layers' by-position buffers in rooms
    /// ([`KvLayout::with_rooms`]): each layer's cached rows, of which a step's list names `rows`, so
    /// that their pages may live on the host ([`stores::Access::Select`]); the index keys, which a step
    /// reads whole ([`stores::Access::Scan`]); and a looped layer's ring behind its rows, which every
    /// position holds whole. Read off the layers, so a later change of their form or of the ring's
    /// rows is the declaration's too. A context shorter than a ring is counted the whole ring. A
    /// latent layer over a window keeps its ring flat and declares nothing. The stage's scratch counts one
    /// layer's rows more over the context, the copy a prompt pass reads them from.
    #[must_use]
    pub fn with_latent_rooms(self, rows: u64) -> KvLayout {
        KvLayout {
            latent_rooms: Some(rows),
            ..self
        }
        .redeclared()
    }

    /// The rooms of [`KvLayout::with_latent_rooms`] over the layers as they stand; any other
    /// declaration is as it was.
    fn redeclared(self) -> KvLayout {
        let Some(rows) = self.latent_rooms else {
            return self;
        };
        let bufs = |hold| latent_bufs(hold, rows, self.pass_rows);
        let rooms = PosLayout::new(self.holds.iter().map(bufs).collect());
        KvLayout {
            rooms: Some(rooms),
            ..self
        }
    }

    /// The same layout with the by-position buffers `rooms` the body holds in rooms: the part of
    /// each layer's bytes the plan reads at the expert spread's floor
    /// ([`KvBytes::rooms`]). The family that builds the rooms owns the declaration and its
    /// bytes equal the layers' own ([`KvLayout::layer_bytes`]) wherever it names a buffer.
    #[must_use]
    pub fn with_rooms(self, rooms: PosLayout) -> KvLayout {
        KvLayout {
            rooms: Some(rooms),
            ..self
        }
    }

    /// The by-position buffers of `spec`'s relative-position bias layers that attend every
    /// position (no window): each visit's K and V plane ([`REL_BIAS_ROOMS`]), head-major — one run
    /// of `head_dim` f16 values a position for each of the layer's key heads — and read whole
    /// every step ([`stores::Access::Scan`], so card-only whatever `BLOOMERY_KV_HOST` says). A
    /// layer's visits are its loop passes ([`KvLayout::of_visits`]), each its own two planes. The
    /// declaration a body that holds those planes in rooms gives [`KvLayout::with_rooms`]: its
    /// bytes are the part of [`KvLayout::layer_bytes`] that grows with the context, at every
    /// context; a window layer's ring and every conv state are fixed stores and are not in it,
    /// and every other mixer declares nothing here.
    #[must_use]
    pub fn rel_bias_rooms(spec: &ModelSpec) -> PosLayout {
        let layers = spec
            .layers
            .iter()
            .enumerate()
            .map(|(layer, l)| match &l.mixer {
                Mixer::RelBias(a) if a.window.is_none() => {
                    let visits = spec.passes_of(layer);
                    let plane = |what| stores::PosBuf {
                        what,
                        row: u64::from(a.head_dim) * stores::F16_BYTES,
                        per: 1,
                        runs: u64::from(a.kv_heads),
                        access: stores::Access::Scan,
                    };
                    (0..visits)
                        .flat_map(|_| REL_BIAS_ROOMS.map(plane))
                        .collect()
                }
                _ => Vec::new(),
            })
            .collect();
        PosLayout::new(layers)
    }

    /// The same layout for a family whose body yields host experts to the growth of its
    /// host-backed rooms' pages as the positions pass the plan's floor (its `KvRoomBody::host_grow`
    /// and `host_asks`): a plan with a floor and `BLOOMERY_KV_HOST` other than `off` then charges
    /// the host K/V at the floor ([`KvBytes::host_yields`]). The family opts in by its body's
    /// wiring; a layout with no `Select` buffer has no host term to grow whatever is said here.
    #[must_use]
    pub fn with_host_yields(self) -> KvLayout {
        KvLayout {
            host_yields: true,
            ..self
        }
    }

    /// The same layout with each delta-rule layer's state `lanes` lanes: a load that verifies
    /// `lanes` rows a pass keeps one a row.
    #[must_use]
    pub fn with_lanes(self, lanes: NonZeroUsize) -> KvLayout {
        KvLayout { lanes, ..self }
    }

    /// The bytes of layers `layers` at `ctx_max` positions: what a card that runs them holds beside
    /// its weights ([`KvBytes::layer_bytes`] summed).
    #[must_use]
    pub fn bytes(&self, layers: Range<usize>, ctx_max: u64) -> u64 {
        layers.map(|l| self.layer_bytes(l, ctx_max)).sum()
    }

    /// The K and V rows layer `layer` holds at `ctx_max`. A layer that keeps no positions, or is
    /// past the trunk, holds none. The index keys of a layer that selects blocks are not counted
    /// here: it has no window, so they are one for each of the `ctx_max` positions
    /// ([`KvBytes::layer_bytes`] adds them). A relative-position bias layer's rows are its visits'
    /// — the loop's passes inside its core. A looped latent layer's are its first pass's and its
    /// later passes' rings. A compressing latent layer's are its ring's, every slot whatever the
    /// context; its pooled rows are not raw rows.
    #[must_use]
    pub fn rows_at(&self, layer: usize, ctx_max: u64) -> u64 {
        match self.holds.get(layer) {
            Some(Hold::Attention { window, .. }) => self.rows.count(*window, ctx_max),
            Some(Hold::Banks { window, later, .. }) => {
                stores::later_rows(*window, self.pass_rows, ctx_max)
                    .saturating_mul(*later)
                    .saturating_add(ctx_max)
            }
            Some(Hold::Compressed { window, .. }) => *window,
            Some(Hold::RelBias { window, visits, .. }) => {
                self.rows.count(*window, ctx_max).saturating_mul(*visits)
            }
            _ => 0,
        }
    }

    /// The card copy a prompt pass reads one layer's cached rows from while pages of them lie on the
    /// host: the largest layer's rows, its ring among them, for a body that holds its latent rows in
    /// rooms ([`KvLayout::with_latent_rooms`]); 0 for any other.
    fn stage_copy_bytes(&self, ctx_max: u64) -> u64 {
        let rows = |(l, hold): (usize, &Hold)| match hold {
            Hold::Attention {
                row,
                latent: Some(_),
                window: None,
                ..
            }
            | Hold::Banks { row, .. } => self.rows_at(l, ctx_max).saturating_mul(*row),
            _ => 0,
        };
        let largest = || self.holds.iter().enumerate().map(rows).max();
        self.latent_rooms.and_then(|_| largest()).unwrap_or(0)
    }

    /// One resident sequence's stores over the trunk, nothing beside them.
    #[must_use]
    pub fn seq_terms(&self) -> SeqTerms<'_> {
        SeqTerms {
            layers: Stores {
                kv: self,
                count: self.holds.len(),
            },
            draft: None,
            beside: 0,
        }
    }
}

/// One stored layer's hold, the walk's collected facts beside it: the arm [`KvLayout::of`] and
/// [`KvLayout::of_visits`] share. A relative-position bias layer is refused here — its stores
/// count its visits, which the mixers alone do not name ([`KvLayout::of_visits`]).
fn hold_of(
    layer: usize,
    mixer: &Mixer,
    ropes: &mut Vec<(u32, u32)>,
    sink_row: &mut u64,
) -> Result<Hold, PlacementError> {
    let mut note = |rope: &models::Rope| {
        if rope.mode != RopeMode::None {
            let rope = (rope.base.to_bits(), rope.dims);
            if !ropes.contains(&rope) {
                ropes.push(rope);
            }
        }
    };
    Ok(match mixer {
        Mixer::Gqa(g) => {
            let index = match index_row(g) {
                Ok(index) => index,
                Err(what) => return Err(unsized_store(layer, what)),
            };
            note(&g.rope);
            *sink_row = (*sink_row).max(index);
            if let Some(Selector::BlockMax { rope, .. }) = &g.select {
                note(rope);
            }
            Hold::Attention {
                row: u64::from(g.kv_heads)
                    * (u64::from(g.head_dim) + u64::from(g.value_dim))
                    * stores::F16_BYTES,
                gqa: Some((
                    u64::from(g.kv_heads),
                    u64::from(g.head_dim),
                    u64::from(g.value_dim),
                )),
                latent: None,
                index,
                pooled: NO_POOL,
                window: g.window.map(u64::from),
            }
        }
        // A latent layer that compresses and windows nothing holds a plane of one row a
        // position, the latent and the key values beside it, in f16 — none when another
        // layer wrote the rows it reads — and the index keys its own indexer writes, one a
        // position or one a pool of positions.
        Mixer::Latent(a) if a.compress.is_none() && a.window.is_none() => {
            let (index, pooled) = match (latent_index_row(a), latent_pool_row(a)) {
                (Ok(index), Ok(pooled)) => (index, pooled),
                (Err(what), _) | (_, Err(what)) => return Err(unsized_store(layer, what)),
            };
            match (a.cache, pooled) {
                (Source::Own(()), pooled) => Hold::Attention {
                    row: LatentRow::of(a).f16_bytes(),
                    gqa: None,
                    latent: Some(LatentRow::of(a)),
                    index,
                    pooled,
                    window: None,
                },
                (Source::From(_), NO_POOL) => Hold::Reader { index },
                (Source::From(_), _) => {
                    return Err(unsized_store(
                        layer,
                        "a latent mixer that reads another layer's rows and pools keys",
                    ));
                }
            }
        }
        Mixer::Latent(a) if a.compress.is_some() => match compressed_hold(a) {
            Ok(hold) => hold,
            Err(what) => return Err(unsized_store(layer, what)),
        },
        // A latent layer over a window of positions that compresses and selects nothing
        // holds its own rows on the ring, as a GQA window layer does.
        Mixer::Latent(a)
            if a.compress.is_none() && a.select.is_none() && matches!(a.cache, Source::Own(())) =>
        {
            Hold::Attention {
                row: LatentRow::of(a).f16_bytes(),
                gqa: None,
                latent: Some(LatentRow::of(a)),
                index: 0,
                pooled: NO_POOL,
                window: a.window.map(u64::from),
            }
        }
        Mixer::DeltaRule(d) => Hold::State {
            fixed: state_bytes(d),
            v_heads: d.v_heads as usize,
            d: d.d as usize,
        },
        Mixer::None => Hold::Nothing,
        Mixer::RelBias(_) => {
            return Err(unsized_store(
                layer,
                "a relative-position bias mixer: its stores are its visits', which the \
                 description's loop names ([`KvLayout::of_visits`])",
            ));
        }
        other => return Err(unsized_store(layer, other.what())),
    })
}

/// What stored layer `layer` holds when `loop_` runs it more than once, `once` being its hold for
/// one run ([`hold_of`]). A layer that keeps nothing keeps nothing however often it runs. A latent
/// layer that keeps a row and an index key a position is the two-bank form
/// ([`models::LoopSpec::later_window`]). Any other hold, and a latent layer whose later passes are
/// not said to read the first's rows, is refused by name: sized as one run, its later passes' stores
/// would be missing from the plan.
fn looped_hold(layer: usize, once: Hold, loop_: LoopSpec) -> Result<Hold, PlacementError> {
    match (once, loop_.later_window) {
        (Hold::Nothing, _) => Ok(Hold::Nothing),
        (
            Hold::Attention {
                row,
                latent: Some(latent),
                index,
                pooled: NO_POOL,
                window: None,
                ..
            },
            Some(window),
        ) => Ok(Hold::Banks {
            row,
            latent,
            index,
            window: u64::from(window),
            later: u64::from(loop_.passes) - 1,
        }),
        _ => Err(unsized_store(
            layer,
            "a mixer a loop runs more than once, whose later passes' stores are not a window of \
             latent rows beside the first pass's",
        )),
    }
}

/// The layout of a walk's `holds`: the ring rows, one rope table a distinct rope, the widest
/// selector's sink row and the plain defaults of the fields a family's own builder sets.
fn built(holds: Vec<Hold>, ropes: Vec<(u32, u32)>, sink_row: u64) -> KvLayout {
    KvLayout {
        holds,
        rows: Rows::Ring,
        rope_row: ropes
            .iter()
            .map(|&(_, dims)| u64::from(dims) * stores::F32_BYTES)
            .sum(),
        sink_row,
        scratch_row: 0,
        scratch_block: (0, 1),
        rooms: None,
        lanes: NonZeroUsize::MIN,
        host_yields: false,
        full_kv: KvPair::F16,
        latent_kv: KvSideFmt::F16,
        latent_rooms: None,
        pass_rows: stores::PROMPT_BATCH,
    }
}

/// A latent layer's by-position buffers ([`KvLayout::with_latent_rooms`]), `rows` of its cached rows
/// read a step and `pass_rows` appended by the body's widest launch.
fn latent_bufs(hold: &Hold, rows: u64, pass_rows: u64) -> Vec<stores::PosBuf> {
    let buf = |what, row, per, access| stores::PosBuf {
        what,
        row,
        per,
        runs: 1,
        access,
    };
    let cached = |row| buf(LATENT_ROOM, row, 1, stores::Access::Select { rows });
    let keys = |row| (row > 0).then(|| buf(INDEX_ROOM, row, 1, stores::Access::Scan));
    match *hold {
        Hold::Attention {
            row,
            latent: Some(_),
            index,
            window: None,
            ..
        } => [Some(cached(row)), keys(index)]
            .into_iter()
            .flatten()
            .collect(),
        Hold::Banks {
            row,
            index,
            window,
            later,
            ..
        } => {
            let ring = stores::later_rows(window, pass_rows, u64::MAX)
                .saturating_mul(later)
                .saturating_mul(row);
            // One row of the ring's bytes at any position.
            let ring = buf(LATENT_RING, ring, u64::MAX, stores::Access::Scan);
            [Some(cached(row)), keys(index), Some(ring)]
                .into_iter()
                .flatten()
                .collect()
        }
        Hold::Reader { index } => keys(index).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// A trunk's short-convolution state a visit, in bytes: the last `taps − 1` inputs over
/// `2·kv + 2·hidden` channels of its widest relative-position bias layer, f32 — the reference's
/// one recurrent state buffer a cache slot, its channels the widest layer's
/// (src/models/inkling2.cpp:78-87). With a `pass`, the ring the body builds for a verify window of
/// that many rows instead: `taps − 1 + pass` rows ([`stores::conv_ring_bytes_for`]). 0 for a trunk
/// that holds no such layer.
fn conv_state_bytes(spec: &ModelSpec, pass: Option<usize>) -> u64 {
    let mut channels = 0;
    let mut taps = 0;
    for l in &spec.layers {
        if let Mixer::RelBias(a) = &l.mixer {
            channels = channels.max(
                2 * u64::from(a.kv_heads) * u64::from(a.head_dim) + 2 * u64::from(spec.hidden),
            );
            taps = taps.max(u64::from(a.taps));
        }
    }
    match pass {
        Some(pass) if taps > 0 => stores::conv_ring_bytes_for(taps as usize, pass, channels),
        _ => channels * taps.saturating_sub(1) * stores::F32_BYTES,
    }
}

/// The bytes of index key a position a GQA layer keeps: 0 for a layer that selects nothing, one f16
/// key of the selector's `d` values for a layer that selects blocks or ranks every position by the
/// stream top-k over keys its indexer projects from the layer input (Mistral 5's attention). A
/// selector of another kind, or either beside a window (the index keys span every position), is
/// `Err` with the words a refusal names the mixer by.
fn index_row(g: &Gqa) -> Result<u64, &'static str> {
    match (&g.select, g.window) {
        (None, _) => Ok(0),
        (Some(Selector::BlockMax { d, .. }), None) => Ok(u64::from(*d) * stores::F16_BYTES),
        (
            Some(Selector::StreamTopK {
                d,
                keys: Source::Own(IndexKeys::FromInput { .. }),
                candidates: None,
                ..
            }),
            None,
        ) => Ok(u64::from(*d) * stores::F16_BYTES),
        (Some(Selector::BlockMax { .. }), Some(_)) => {
            Err("a GQA mixer with a block selector and a window")
        }
        (Some(_), _) => Err("a GQA mixer with a selector other than the block selector"),
    }
}

/// The bytes of index key a position a latent layer keeps: 0 for a layer that selects nothing or
/// reads the keys another layer wrote, one f16 key of the selector's `d` values for a layer whose
/// indexer projects keys of its own from the layer input. A selector of another kind, or one that
/// ranks a candidate pool first or pools its keys from rows, is `Err` with the words a refusal
/// names the mixer by.
fn latent_index_row(a: &Latent) -> Result<u64, &'static str> {
    match &a.select {
        None => Ok(0),
        Some(Selector::StreamTopK {
            candidates: Some(_),
            ..
        }) => Err("a latent mixer whose selector ranks a candidate pool first"),
        Some(Selector::StreamTopK {
            keys: Source::From(_),
            ..
        }) => Ok(0),
        Some(Selector::StreamTopK {
            d,
            keys: Source::Own(IndexKeys::FromInput { .. }),
            ..
        }) => Ok(u64::from(*d) * stores::F16_BYTES),
        Some(Selector::StreamTopK {
            keys: Source::Own(_),
            ..
        }) => Err("a latent mixer whose index keys are pooled from rows"),
        // The gated token pools' keys are a pool's, not a position's ([`latent_pool_row`]).
        Some(Selector::TokenPool {
            rule: PoolRule::Gated { .. } | PoolRule::GatedLayerNorm { .. },
            ..
        }) => Ok(0),
        Some(_) => {
            Err("a latent mixer with a selector other than the stream top-k or the gated pool")
        }
    }
}

/// A layer's pooled index keys: `(bytes, positions)`, `bytes` held for each `positions` of the
/// context or part of them. [`NO_POOL`] for a layer that pools none.
type Pooled = (u64, u64);

/// The pooled index keys of a layer that pools none.
const NO_POOL: Pooled = (0, 1);

/// The pooled index keys a latent layer keeps: [`NO_POOL`] for a layer that selects nothing or
/// selects otherwise, and for a gated token pool ([`Selector::TokenPool`] under
/// [`PoolRule::Gated`] or [`PoolRule::GatedLayerNorm`]) one f16 key of the selector's `d` values
/// and its f32 score a pool of `pool` positions, the open pool counted whole. Another pool rule is
/// `Err` with the words a refusal names the mixer by.
fn latent_pool_row(a: &Latent) -> Result<Pooled, &'static str> {
    match &a.select {
        Some(Selector::TokenPool {
            d,
            pool,
            rule: PoolRule::Gated { .. } | PoolRule::GatedLayerNorm { .. },
            ..
        }) if *pool > 0 => Ok((
            u64::from(*d) * stores::F16_BYTES + stores::F32_BYTES,
            u64::from(*pool),
        )),
        Some(Selector::TokenPool { .. }) => {
            Err("a latent mixer whose token pool is not the gated pool of a positive width")
        }
        _ => Ok(NO_POOL),
    }
}

/// The stores of latent layer `a`, which compresses: one f16 row of its latent values a position
/// on a ring of its last `window` positions, one pooled row of the same width every `ratio`
/// positions, and its compressor's pooling state, the last `ratio` projections' values and scores
/// of the latent's width in f32. The one layout this owner knows the bytes of: the layer owns its
/// rows and its compressor, scores its pools (gated) over groups that do not overlap, attends a
/// window beside the pooled stream, selects nothing and keeps no key values beside the latent.
/// Any other is `Err` with the words a refusal names the mixer by.
fn compressed_hold(a: &Latent) -> Result<Hold, &'static str> {
    let Some(Compress { ratio, rows }) = &a.compress else {
        return Err("a latent mixer that compresses nothing, read as one that compresses");
    };
    let ratio = u64::from(*ratio);
    if ratio == 0 {
        return Err("a compressing latent mixer that pools no position");
    }
    if !matches!(
        rows,
        Source::Own(Compressor {
            gated: true,
            overlap: false,
            ..
        })
    ) {
        return Err(
            "a compressing latent mixer whose pooled rows are not its own gated compressor's \
             over groups that do not overlap",
        );
    }
    if a.cache != Source::Own(()) {
        return Err("a compressing latent mixer that reads another layer's rows");
    }
    if a.select.is_some() {
        return Err("a compressing latent mixer that selects");
    }
    if a.pe != 0 {
        return Err("a compressing latent mixer with key values beside the latent");
    }
    let Some(window) = a.window.filter(|&w| w > 0) else {
        return Err("a compressing latent mixer with no window beside the pooled stream");
    };
    let latent = u64::from(a.latent);
    Ok(Hold::Compressed {
        row: latent * stores::F16_BYTES,
        window: u64::from(window),
        ratio,
        state: 2 * ratio * latent * stores::F32_BYTES,
    })
}

/// The refusal of layer `layer`, a mixer this owner does not size (`what` names it).
fn unsized_store(layer: usize, what: &str) -> PlacementError {
    PlacementError::Unimplemented(vec![Unimplemented {
        layer: Some(layer),
        feature: format!(
            "{what}: this plan sizes the stores of a GQA layer (plain, or selecting blocks), a latent \
             layer (plain, over a window, selecting by the stream top-k over keys of the layer \
             input or by the gated token pool, compressing by a gated compressor of its own \
             beside a window, or looped with its later passes over a window beside the first's \
             rows) and a delta-rule layer"
        ),
    }])
}

/// A delta-rule layer's first state lane and conv ring in bytes, its stamps apart.
fn state_bytes(d: &DeltaRule) -> u64 {
    let (v_heads, k_heads) = (d.v_heads as usize, d.k_heads as usize);
    let (state, conv) = (d.d as usize, d.conv as usize);
    stores::recurrent_bytes(v_heads, k_heads, state, conv)
}

impl KvBytes for KvLayout {
    fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
        match self.holds.get(layer) {
            Some(Hold::Attention {
                row,
                index,
                pooled: (pool_bytes, per),
                ..
            }) => self
                .rows_at(layer, ctx_max)
                .saturating_mul(*row)
                .saturating_add(ctx_max.saturating_mul(*index))
                .saturating_add(ctx_max.div_ceil(*per).saturating_mul(*pool_bytes)),
            Some(Hold::Banks { row, index, .. }) => self
                .rows_at(layer, ctx_max)
                .saturating_mul(*row)
                .saturating_add(ctx_max.saturating_mul(*index)),
            Some(Hold::Reader { index }) => ctx_max.saturating_mul(*index),
            Some(Hold::Compressed {
                row,
                window,
                ratio,
                state,
            }) => (*window)
                .saturating_add(ctx_max.div_ceil(*ratio))
                .saturating_mul(*row)
                .saturating_add(*state),
            Some(Hold::State { fixed, v_heads, d }) => {
                fixed + stores::delta_lane_bytes(*v_heads, *d, self.lanes.get())
            }
            Some(Hold::RelBias {
                row,
                window,
                conv,
                visits,
            }) => self
                .rows
                .count(*window, ctx_max)
                .saturating_mul(*row)
                .saturating_add(*conv)
                .saturating_mul(*visits),
            Some(Hold::Nothing) | None => 0,
        }
    }

    fn rooms(&self) -> Option<&PosLayout> {
        self.rooms.as_ref()
    }

    fn stage_position_bytes(&self, ctx_max: u64) -> u64 {
        let (bytes, block) = self.scratch_block;
        (self.rope_row + self.sink_row + self.scratch_row) * ctx_max
            + bytes.saturating_mul(ctx_max.div_ceil(block))
    }

    fn host_yields(&self) -> bool {
        self.host_yields && self.rooms.as_ref().is_some_and(PosLayout::host_capable)
    }
}

/// The pin of a family's ring under the one rule: `plain` streamed ([`PlanInputs::streaming`]) plans
/// the experts a layer keeps and the expert bytes of the plan that holds the ring's floor in its
/// prompt reserve (the ring's bytes at the floor, the reserve the experts are fitted around), then
/// counts the ring as the stage card's ring term: a half of at least the floor, the largest the
/// headroom every other term leaves holds (or the most host experts a layer leaves), its bytes
/// [`StreamRing::bytes`] of that half, the prompt term the plain plan's; the ring's room
/// ([`ring_room_of`]) is that term less the pass, and none on the plain plan, which counts no ring
/// term. Returns the stage card and the experts a layer keeps.
#[cfg(test)]
pub(crate) fn assert_ring_cap<H: Clone>(
    plain: &PlanInputs<H>,
    ring: StreamRing,
    machine: &Machine,
    ctx: u64,
) -> (crate::placement::CardTotals, Vec<u64>) {
    let floor_bytes = ring.bytes(ring.floor);
    let streamed = plain.clone().streaming(ring);
    let old = plain
        .clone()
        .with_prompt_reserve(plain.prompt_reserve + floor_bytes);
    let levers = PlanLevers::default();
    let (new_plan, old_plan) = (
        streamed
            .plan(machine, ctx, &levers)
            .expect("the streamed plan"),
        old.plan(machine, ctx, &levers)
            .expect("the plan with the floor in its reserve"),
    );
    assert_eq!(
        new_plan.n_l, old_plan.n_l,
        "the experts a layer keeps on the cards"
    );
    let (stage, was) = (&new_plan.cards[0], &old_plan.cards[0]);
    assert_eq!(stage.expert_bytes, was.expert_bytes);
    assert_eq!(stage.prompt_bytes + floor_bytes, was.prompt_bytes);
    assert_eq!(was.ring_bytes, 0);
    assert!(new_plan.cards[1..].iter().all(|c| c.ring_bytes == 0));
    // The ring's room is the plan's ring term: none on the plan that counts none.
    assert_eq!(
        ring_room_of(&old_plan, &ring),
        0,
        "no ring term, no ring room"
    );
    assert_eq!(
        ring_room_of(&new_plan, &ring),
        ring_room_cap(stage.ring_bytes, ring.pass_bytes(stage.ring_half)),
        "the ring's room is its term less the pass"
    );
    assert!(stage.ring_half >= ring.floor, "the floor is reserved");
    assert_eq!(stage.ring_bytes, ring.bytes(stage.ring_half));
    // The ring is the last term: what the floor left in the headroom, less the margin, holds it.
    let margin = i128::from(machine.cards[0].margin_bytes);
    if stage.ring_half > ring.floor {
        assert!(
            i128::from(stage.ring_bytes) <= was.headroom_bytes + i128::from(floor_bytes) - margin,
            "the grown ring fits the headroom"
        );
    }
    assert_eq!(
        stage.headroom_bytes,
        was.headroom_bytes + i128::from(floor_bytes) - i128::from(stage.ring_bytes)
    );
    (stage.clone(), new_plan.n_l.clone())
}

/// The pin of the ring's growth past its floor, on `base` with its stage card's usable bytes set
/// to those the plan of a ring of a floor and a slot `shrink` times smaller than the family's (the
/// small headers hold fewer experts a layer than the family's floor, and a card's headroom under
/// one expert holds several slots) keeps `experts` experts on, and then
/// `steps` cards more by `step` bytes each ([`assert_ring_cap`] on every one): the half grows past
/// the floor on some card, every grown ring fits the headroom the experts leave and is
/// [`StreamRing::bytes`] of its half, and the experts a layer keeps are those of the floor's plan.
/// Returns the largest half planned.
#[cfg(test)]
pub(crate) fn assert_ring_grows<H: Clone>(
    plain: &PlanInputs<H>,
    ring: StreamRing,
    shrink: u64,
    base: &Machine,
    (experts, steps, step): (u64, u64, u64),
    ctx: u64,
) -> u64 {
    let small = StreamRing {
        floor: (ring.floor / shrink).max(1),
        slot: ring.slot / shrink,
        ..ring
    };
    let streamed = plain.clone().streaming(small);
    let on = |usable: u64| {
        let mut m = base.clone();
        m.cards[0].usable_bytes = usable;
        m.cards[0].free_bytes = None;
        m
    };
    let holds = |usable: u64| {
        streamed
            .plan(&on(usable), ctx, &PlanLevers::default())
            .is_ok_and(|p| p.n_l.iter().sum::<u64>() >= experts)
    };
    let (mut lo, mut hi) = (0u64, 1u64 << 40);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let grown = (0..steps)
        .map(|k| {
            assert_ring_cap(plain, small, &on(hi + k * step), ctx)
                .0
                .ring_half
        })
        .max()
        .expect("a card");
    assert!(
        grown > small.floor,
        "no card of {steps} left the headroom for a half past the floor of {}: {grown}",
        small.floor
    );
    grown
}

#[cfg(test)]
mod slot_reserve_tests {
    use super::{PassGraphs, SlotReserve};
    use std::num::NonZeroUsize;

    /// The graphs of a load follow its sets of busy sequences up to the bound, and one sequence reserves nothing.
    #[test]
    fn pass_graphs_count_the_sets_of_busy_sequences_within_the_bound() {
        const MIB: u64 = 1 << 20;
        let graphs = PassGraphs {
            held: 16,
            slots: 8,
            nodes: 9 * 52 + 8,
            nodes_a_slot: 3 * 52,
        };
        let r = SlotReserve {
            pass: 5,
            each: 1,
            graphs,
        };
        let at = |n: usize| r.bytes(NonZeroUsize::new(n).expect("a count"));
        assert_eq!(at(1), 0);
        // Sets of two or more: 1, 4, 11, then the bound; 788, 944, 1,100 and 1,724 nodes of 10,752 B in 2 MiB steps.
        assert_eq!(at(2), 5 + 1 + 10 * MIB);
        assert_eq!(at(3), 5 + 2 + 4 * 10 * MIB);
        assert_eq!(at(4), 5 + 3 + 11 * 12 * MIB);
        assert_eq!(at(8), 5 + 7 + 16 * 18 * MIB);
        assert_eq!(at(9), 5 + 8 + 16 * 18 * MIB);
        assert_eq!(at(70), 5 + 69 + 16 * 18 * MIB);
        let none = SlotReserve {
            graphs: PassGraphs::default(),
            ..r
        };
        assert_eq!(none.bytes(NonZeroUsize::new(4).expect("a count")), 5 + 3);
    }
}

#[cfg(test)]
mod tests {
    /// The common ring owner: the largest half that fits, none when not one slot does, the cap
    /// the term less the pass; a reserved floor holds whatever the room, grows to what fits up to
    /// the cap, and a floor at the cap is a fixed ring.
    #[test]
    fn the_ring_is_planned_by_one_rule() {
        let bytes = |h: u64| ring_halves_bytes(10, h) + ring_route_bytes(64, h as usize);
        assert_eq!(plan_ring_last(bytes(5), (0, 8), bytes), Some((5, bytes(5))));
        assert_eq!(
            plan_ring_last(bytes(5) - 1, (0, 8), bytes),
            Some((4, bytes(4)))
        );
        assert_eq!(plan_ring_last(u64::MAX, (0, 8), bytes), Some((8, bytes(8))));
        assert_eq!(plan_ring_last(0, (0, 8), bytes), None);
        assert_eq!(plan_ring_last(u64::MAX, (0, 0), bytes), None);
        // A floor of 3 holds in a room under 2 slots and in none; it grows with the room to the cap.
        assert_eq!(
            plan_ring_last(bytes(2) - 1, (3, 8), bytes),
            Some((3, bytes(3)))
        );
        assert_eq!(plan_ring_last(0, (3, 8), bytes), Some((3, bytes(3))));
        assert_eq!(plan_ring_last(bytes(5), (3, 8), bytes), Some((5, bytes(5))));
        assert_eq!(plan_ring_last(u64::MAX, (3, 8), bytes), Some((8, bytes(8))));
        // A floor at the cap is fixed: the room does not move it.
        assert_eq!(plan_ring_last(u64::MAX, (3, 3), bytes), Some((3, bytes(3))));
        assert_eq!(plan_ring_last(0, (3, 3), bytes), Some((3, bytes(3))));
        assert_eq!(
            ring_room_cap(bytes(5), ring_route_bytes(64, 5)),
            ring_halves_bytes(10, 5)
        );
    }

    use gguf::GgmlType;
    use models::{
        Candidates, Compress, Compressor, DeltaKind, Gqa, IndexKeys, KdaGate, Latent, LatentOut,
        LatentUp, Mamba2, OutGate, PoolRule, Rope,
    };
    use runtime::stores::ring_rows;

    use super::*;
    use crate::placement::accepts::Program;
    use crate::placement::{CardFormat, ModelTensor, Role, RoutedRule};

    /// A GQA layer of `kv` key heads, key width `k` and value width `v`, a window of `window`
    /// positions or none, and a rope of `rope` (base, dims) or none.
    fn gqa(kv: u32, (k, v): (u32, u32), window: Option<u32>, rope: Option<(f32, u32)>) -> Mixer {
        Mixer::Gqa(Gqa {
            heads: kv * 4,
            kv_heads: kv,
            head_dim: k,
            value_dim: v,
            rope: rope.map_or(
                Rope {
                    mode: RopeMode::None,
                    dims: 0,
                    base: 0.0,
                    yarn: None,
                    factors: false,
                },
                |(base, dims)| Rope {
                    mode: RopeMode::Neox,
                    dims,
                    base,
                    yarn: None,
                    factors: false,
                },
            ),
            qk_norm: false,
            o_norm: false,
            out_gate: OutGate::None,
            select: None,
            window,
            sinks: false,
            value_scale: None,
        })
    }

    /// `mixer`, a GQA layer, selecting blocks by an index key of `d` values: its rope the
    /// selector's too, as the family's description gives it.
    fn selecting(mixer: Mixer, d: u32) -> Mixer {
        let Mixer::Gqa(g) = mixer else {
            panic!("{mixer:?} is not a GQA layer");
        };
        Mixer::Gqa(Gqa {
            select: Some(Selector::BlockMax {
                heads: g.kv_heads,
                d,
                top_k: 16,
                block: 128,
                local: 1,
                rope: g.rope,
            }),
            ..g
        })
    }

    /// A layer's rows: its own key-head count's key and value rows in f16 a position. Layers 1 and
    /// 2 are a window of 8; 0 and 3 are full. At 9 positions the ring still holds every position,
    /// because [`ring_rows`] pads the window plus one prompt batch past 9. Past that pad the ring
    /// stays at the pad and the plane grows with the context. A layer past the trunk holds nothing.
    /// The widths are key 16 and value 8 values, 2 key heads on a full layer and 1 on a window one.
    #[test]
    fn layer_bytes() {
        let pad = ring_rows(8, u64::MAX);
        assert!(pad > 9, "the ring pad is past the 9-position case");
        let mixers = [
            gqa(2, (16, 8), None, None),
            gqa(1, (16, 8), Some(8), None),
            gqa(1, (16, 8), Some(8), None),
            gqa(2, (16, 8), None, None),
        ];
        let ring = KvLayout::of(&mixers).expect("GQA layers are sized");
        let plane = ring.clone().with_rows(Rows::Plane);
        for kv in [&ring, &plane] {
            assert_eq!(kv.layer_bytes(0, 9), 9 * 2 * 48);
            assert_eq!(kv.layer_bytes(1, 9), 9 * 48);
            assert_eq!(kv.layer_bytes(4, 9), 0);
            assert_eq!(kv.bytes(0..4, 1), 6 * 48);
            assert_eq!(kv.bytes(0..4, 9), 9 * 6 * 48);
        }
        let past = pad + 32;
        assert_eq!(ring.rows_at(1, past), pad);
        assert_eq!(plane.rows_at(1, past), past);
        assert_eq!(ring.layer_bytes(1, past), pad * 48);
        assert_eq!(plane.layer_bytes(1, past), past * 48);
        assert_eq!(ring.layer_bytes(0, past), past * 2 * 48);
        assert_eq!(plane.layer_bytes(0, past), past * 2 * 48);
    }

    /// The published MiMo trunk: nine full layers of 4 key heads and thirty-nine window layers of
    /// 8, each value 320 f16 bytes a head. A position is 222,720 B on either term, because the ring
    /// is the context. At the gate context the plane is that figure times 4,160 and the ring is the
    /// full layers' plane plus 768 window rows.
    #[test]
    fn the_ring_bytes_at_the_gate_context() {
        let full = [0usize, 5, 11, 17, 23, 29, 35, 41, 47];
        let mixers: Vec<Mixer> = (0..48)
            .map(|l| {
                if full.contains(&l) {
                    gqa(4, (192, 128), None, None)
                } else {
                    gqa(8, (192, 128), Some(128), None)
                }
            })
            .collect();
        let ring = KvLayout::of(&mixers).expect("GQA layers are sized");
        let plane = ring.clone().with_rows(Rows::Plane);
        assert_eq!(plane.bytes(0..48, 1), 222_720);
        assert_eq!(ring.bytes(0..48, 1), 222_720);
        assert_eq!(plane.bytes(0..48, 4_160), 4_160 * 222_720);
        assert_eq!(ring.bytes(0..48, 4_160), 249_200_640);
        assert_eq!(ring_rows(128, 4_160), 768);
    }

    /// A delta-rule layer at Solar-Open2's published widths (64 heads of 128, conv 4): the state
    /// 64 × 128 × 128 f32 = 4,194,304 B, the conv ring (3 + 8 rows) of the 3 × 64 × 128 q, k and
    /// v channels in f32 = 1,081,344 B, and one lane's u32 stamp = 4 B [derived]: the same on every
    /// context. Mutant: the stamp or the pass rows left out of the ring.
    #[test]
    fn a_delta_rule_layer_holds_its_state_whatever_the_context() {
        let kda = Mixer::DeltaRule(DeltaRule {
            kind: DeltaKind::Kda {
                gate: KdaGate::Softplus,
                beta_scale: 2.0,
            },
            k_heads: 64,
            v_heads: 64,
            d: 128,
            conv: 4,
        });
        let kv = KvLayout::of([&kda, &gqa(8, (128, 128), None, None)]).expect("both are sized");
        assert_eq!(kv.layer_bytes(0, 1), 4_194_304 + 1_081_344 + 4);
        assert_eq!(kv.layer_bytes(0, 1 << 20), kv.layer_bytes(0, 1));
        assert_eq!(kv.rows_at(0, 4096), 0);
        assert_eq!(kv.layer_bytes(1, 4096), 4096 * 2 * 8 * 128 * 2);
    }

    /// One sequence's terms are the layout's stores over the trunk with nothing beside them, and
    /// `slots` sequences count each layer `slots` times — the card's kv class of a load that serves
    /// them.
    #[test]
    fn seq_terms_count_every_sequence() {
        let mixers = [
            gqa(2, (16, 8), None, None),
            gqa(1, (16, 8), Some(8), None),
            gqa(1, (16, 8), Some(8), None),
            gqa(2, (16, 8), None, None),
        ];
        let kv = KvLayout::of(&mixers).expect("GQA layers are sized");
        let terms = kv.seq_terms();
        assert_eq!(terms.bytes(9, 1), kv.bytes(0..4, 9));
        assert_eq!(terms.bytes(9, 3), 3 * kv.bytes(0..4, 9));
        assert_eq!(terms.plan_kv(9, 3), 3 * kv.bytes(0..4, 9));
        let three = terms.slots_of(3);
        for l in 0..4 {
            assert_eq!(three.layer_bytes(l, 9), 3 * kv.layer_bytes(l, 9));
        }
        assert_eq!(three.layer_bytes(4, 9), 0);
    }

    /// The stage's rope rows: one table a distinct rope the rotating layers turn by, `dims` f32
    /// values a position, as the body copies them to its card. Two bases are two tables, the same
    /// base on every layer is one, and a layer that turns nothing adds none.
    #[test]
    fn the_stage_rope_rows_are_a_table_a_rope() {
        let rope = |bases: [f32; 3]| {
            let mixers = bases.map(|b| gqa(1, (16, 8), None, (b > 0.0).then_some((b, 4))));
            KvLayout::of(&mixers)
                .expect("GQA layers are sized")
                .stage_position_bytes(10)
        };
        assert_eq!(rope([1e6, 1e7, 1e6]), 2 * 4 * 4 * 10);
        assert_eq!(rope([1e7, 1e7, 1e7]), 4 * 4 * 10);
        assert_eq!(rope([0.0, 0.0, 0.0]), 0);
        assert_eq!(rope([0.0, 1e7, 0.0]), 4 * 4 * 10);
    }

    /// A body's scratch sized by the context is `row` bytes a position beside the stage's rows,
    /// counted once whatever the resident sequences (the body makes one copy): 7 B a position
    /// beside one rope table of 4 f32 values (16 B) is 23 × 10 = 230 B at 10 positions, and the
    /// same 230 B under three slots. The cache is the layout's own whatever the scratch. Mutant:
    /// the row left out of the stage's bytes reads 160, counted per slot reads 370.
    #[test]
    fn a_position_scratch_is_one_copy_beside_the_stage_rows() {
        let mixers = [gqa(1, (16, 8), None, Some((1e7, 4)))];
        let plain = KvLayout::of(&mixers).expect("GQA layers are sized");
        assert_eq!(plain.stage_position_bytes(10), 16 * 10);
        let kv = plain.clone().with_position_scratch(7);
        assert_eq!(kv.stage_position_bytes(10), (16 + 7) * 10);
        assert_eq!(
            kv.seq_terms().slots_of(3).stage_position_bytes(10),
            (16 + 7) * 10
        );
        assert_eq!(kv.layer_bytes(0, 10), plain.layer_bytes(0, 10));
        assert_eq!(kv.layer_bytes(0, 10), 10 * (16 + 8) * 2);
    }

    /// A body's scratch sized a block of positions is `bytes` for each block over the context, the
    /// last block whole, counted once whatever the resident sequences: 5 B a block of 4 positions
    /// beside the 16 B rope row is 16 × 10 + 5 × 3 = 175 B at 10 positions, 16 × 9 + 5 × 3 = 159 B
    /// at 9 and 16 × 8 + 5 × 2 = 138 B at 8, and the 10-position figure under three slots too.
    /// Mutant: the blocks rounded down read 170 at 10, a block a position reads 210.
    #[test]
    fn a_block_scratch_rounds_the_last_block_up_and_is_one_copy() {
        let mixers = [gqa(1, (16, 8), None, Some((1e7, 4)))];
        let kv = KvLayout::of(&mixers)
            .expect("GQA layers are sized")
            .with_block_scratch(5, 4);
        assert_eq!(kv.stage_position_bytes(10), 16 * 10 + 5 * 3);
        assert_eq!(kv.stage_position_bytes(9), 16 * 9 + 5 * 3);
        assert_eq!(kv.stage_position_bytes(8), 16 * 8 + 5 * 2);
        assert_eq!(
            kv.seq_terms().slots_of(3).stage_position_bytes(10),
            16 * 10 + 5 * 3
        );
    }

    /// A layer that selects blocks keeps one f16 index key of the selector's `d` values for every
    /// position beside its planes, on the plane and on the ring alike (it has no window to cut
    /// them to); a layer that selects nothing keeps none. The widths are 2 key heads, key 16 and
    /// value 8 values (96 B of K and V a position) and an index key of 12 values (24 B): at 9
    /// positions a plain layer is 9 × 96 = 864 B, a selecting one 9 × (96 + 24) = 1,080 B, and past
    /// the ring's pad (where a window layer stops growing) the selecting layer still grows with the
    /// context. Mutant: the index keys left out, counted per window row, or counted on the plain
    /// layer.
    #[test]
    fn a_block_selector_adds_an_index_key_row_a_position() {
        let mixers = [
            gqa(2, (16, 8), None, None),
            selecting(gqa(2, (16, 8), None, None), 12),
            gqa(2, (16, 8), Some(8), None),
        ];
        let ring = KvLayout::of(&mixers).expect("plain and selecting GQA layers are sized");
        let plane = ring.clone().with_rows(Rows::Plane);
        let past = ring_rows(8, u64::MAX) + 32;
        for kv in [&ring, &plane] {
            assert_eq!(kv.layer_bytes(0, 9), 9 * 96);
            assert_eq!(kv.layer_bytes(1, 9), 9 * (96 + 24));
            assert_eq!(kv.layer_bytes(1, past), past * (96 + 24));
            assert_eq!(kv.rows_at(1, past), past);
            assert_eq!(kv.layer_bytes(3, 9), 0);
        }
        assert_eq!(ring.bytes(0..3, 9), 9 * 96 + 9 * 120 + 9 * 96);
    }

    /// A latent layer of 16 latent values and `pe` key values beside them (a cached row of
    /// `(16 + pe) × 2` B), reading the cache `cache` names, selecting by `select`.
    fn latent(pe: u32, cache: Source<()>, select: Option<Selector>) -> Mixer {
        Mixer::Latent(Latent {
            heads: 4,
            q_lora: 0,
            latent: 16,
            up: LatentUp::Absorbed { qk: 8, v: 8 },
            rope: None,
            q_head_norm: false,
            ssmax: false,
            pe,
            cache,
            out_gate: OutGate::None,
            out: LatentOut::Plain,
            window: None,
            sinks: false,
            compress: None,
            select,
        })
    }

    /// A stream top-k of index keys of `d` values, written as `keys` says.
    fn stream(d: u32, keys: Source<IndexKeys>, candidates: Option<Candidates>) -> Selector {
        Selector::StreamTopK {
            heads: 2,
            d,
            k: 4,
            keys,
            list: Source::Own(()),
            candidates,
        }
    }

    /// A body whose indexer keeps f32 keys plans twice the index bytes of every layer that owns
    /// keys, and nothing else: with the layers of the test above (rows of 40 B
    /// a position, index keys of 12 values) the keys are 48 B a position, not 24 B, so layer 1
    /// holds 9 × (40 + 48), layer 2 9 × 48, and the layers that hold no keys hold what they held.
    /// Mutant: the knob left out of a layer kind, or applied to the rows.
    #[test]
    fn f32_index_keys_double_the_index_bytes_alone() {
        let own = Source::Own(());
        let from = Source::From(1);
        let own_keys = Source::Own(IndexKeys::FromInput { norm_eps: 1e-6 });
        let mixers = [
            latent(4, own, None),
            latent(4, own, Some(stream(12, own_keys, None))),
            latent(4, from, Some(stream(12, own_keys, None))),
            latent(4, own, Some(stream(12, Source::From(1), None))),
            latent(4, from, Some(stream(12, Source::From(1), None))),
        ];
        let half = KvLayout::of(&mixers).expect("latent layers are sized");
        let full = half.clone().with_f32_index_keys();
        let at = |kv: &KvLayout| (0..5).map(|l| kv.layer_bytes(l, 9)).collect::<Vec<_>>();
        assert_eq!(at(&half), [9 * 40, 9 * 64, 9 * 24, 9 * 40, 0]);
        assert_eq!(at(&full), [9 * 40, 9 * 88, 9 * 48, 9 * 40, 0]);
        for l in 0..5 {
            assert_eq!(full.rows_at(l, 9), half.rows_at(l, 9), "layer {l}");
        }
    }

    /// A latent layer holds one f16 row a position of its latent and key values (here 16 + 4
    /// values, 40 B) unless another layer wrote the rows it reads, and one f16 index key a position
    /// of the selector's `d` values (here 12, 24 B) unless it reads another layer's keys, the two
    /// independent: layer 0 selects nothing (9 × 40 B at 9 positions), layer 1 owns its rows and its
    /// keys (9 × 64), layer 2 reads another's rows beside keys of its own (9 × 24, no rows), layer 3
    /// owns its rows and reads keys (9 × 40), layer 4 reads both (nothing). A layer of the same
    /// widths with neither fact plans the bytes it did before the stream selector was sized.
    /// Mutant: a cache reader counted a row, a key reader counted its keys, or an owner's rows left
    /// out of a selecting layer.
    #[test]
    fn a_latent_layer_holds_its_rows_and_keys_unless_it_reads_them() {
        let own = Source::Own(());
        let from = Source::From(1);
        let own_keys = Source::Own(IndexKeys::FromInput { norm_eps: 1e-6 });
        let mixers = [
            latent(4, own, None),
            latent(4, own, Some(stream(12, own_keys, None))),
            latent(4, from, Some(stream(12, own_keys, None))),
            latent(4, own, Some(stream(12, Source::From(1), None))),
            latent(4, from, Some(stream(12, Source::From(1), None))),
        ];
        let kv = KvLayout::of(&mixers).expect("latent layers are sized");
        let at = |ctx| (0..5).map(|l| kv.layer_bytes(l, ctx)).collect::<Vec<_>>();
        assert_eq!(at(9), [9 * 40, 9 * 64, 9 * 24, 9 * 40, 0]);
        assert_eq!(at(4096), [4096 * 40, 4096 * 64, 4096 * 24, 4096 * 40, 0]);
        assert_eq!(kv.bytes(0..5, 9), 9 * (40 + 64 + 24 + 40));
        for l in 0..5 {
            assert_eq!(
                kv.rows_at(l, 9),
                if l == 2 || l == 4 { 0 } else { 9 },
                "layer {l}"
            );
        }
        assert_eq!(kv.stage_position_bytes(9), 0);
    }

    /// A trunk of three latent layers of 32 latent values and 4 key values (a row of 72 B), the first
    /// selecting by keys of its own and the others by its list, the last two walked by `loop_`.
    fn looped(loop_: LoopSpec) -> models::ModelSpec {
        let wide = |select| match latent(4, Source::Own(()), Some(select)) {
            Mixer::Latent(a) => Mixer::Latent(Latent { latent: 32, ..a }),
            _ => unreachable!("a latent layer"),
        };
        let own = stream(
            12,
            Source::Own(IndexKeys::FromInput { norm_eps: 1e-6 }),
            None,
        );
        let shared = stream(12, Source::From(0), None);
        let base = mini_spec();
        let layers = [own.clone(), own, shared].map(|select| models::LayerSpec {
            mixer: wide(select),
            ..base.layers[0].clone()
        });
        models::ModelSpec {
            layers: layers.to_vec(),
            loop_: Some(loop_),
            ..base
        }
    }

    /// The looped layers 1 and 2 of [`looped`], three passes, later ones over a window of 8.
    const THREE_PASSES: LoopSpec = LoopSpec {
        core_start: 1,
        core_end: 3,
        passes: 3,
        gate_rank: None,
        damp: true,
        later_window: Some(8),
    };

    /// A latent layer a loop runs three times, its later passes over a window of 8 beside the first
    /// pass's rows, is one tensor: a row a position, and two rings of the window's rows and one
    /// fewer than the widest launch's. Its index keys are the first pass's alone. A layer outside
    /// the loop, and every layer of a loopless trunk, is a row a position. The same rule whatever
    /// the row's format: q8_0 packs the 32 latent values in 34 B and leaves the 4 key values f16.
    /// Mutants: a ring a pass counted for the first too, the ring padded as a window layer's, the
    /// index keys a pass, `with_latent_kv` skipping the looped layers.
    #[test]
    fn a_looped_latent_layer_is_its_rows_and_a_ring_a_later_pass() {
        let one = NonZeroU64::MIN;
        let spec = looped(THREE_PASSES);
        let kv = KvLayout::of_visits(&spec).expect("the looped form is sized");
        let at = |kv: &KvLayout, ctx| [0, 1, 2].map(|l| kv.layer_bytes(l, ctx));
        let step = kv.clone().with_pass_rows(one);
        assert_eq!([0, 1, 2].map(|l| step.rows_at(l, 100)), [100, 116, 116]);
        assert_eq!(
            at(&step, 100),
            [100 * (72 + 24), 116 * 72 + 100 * 24, 116 * 72]
        );
        // A prompt batch's launch, where no body names its own: 8 + 511 rows a ring.
        assert_eq!(kv.rows_at(1, 4_096), 4_096 + 2 * 519);
        // A context under the ring holds a position a row.
        assert_eq!(kv.rows_at(1, 100), 300);
        let q8 = step
            .clone()
            .with_latent_kv(KvSideFmt::Q8_0)
            .expect("32 values are whole blocks");
        assert_eq!(
            at(&q8, 100),
            [100 * (42 + 24), 116 * 42 + 100 * 24, 116 * 42]
        );
        assert_eq!(
            (step.latent_kv(), q8.latent_kv()),
            (KvSideFmt::F16, KvSideFmt::Q8_0)
        );
        // What the server's flags name is the latent's format, and only one of the two.
        let pair = |k, v| step.clone().with_cache_kv(KvPair { k, v });
        let flags = pair(KvSideFmt::Q8_0, KvSideFmt::Q8_0).expect("one format");
        assert_eq!(at(&flags, 100), at(&q8, 100));
        assert_eq!(flags.latent_kv(), KvSideFmt::Q8_0);
        let e = pair(KvSideFmt::Q8_0, KvSideFmt::F16).expect_err("two formats of one row");
        assert!(e.to_string().contains("--cache-type-v"), "{e}");
        let wide = step.with_f32_index_keys();
        assert_eq!(wide.layer_bytes(1, 100), 116 * 72 + 100 * 48);
        let plain = models::ModelSpec {
            loop_: None,
            ..spec
        };
        let kv = KvLayout::of_visits(&plain).expect("sized");
        assert_eq!([0, 1, 2].map(|l| kv.rows_at(l, 100)), [100; 3]);
    }

    /// A latent trunk's rooms are its layers' bytes, whatever is asked of the layout after they are
    /// declared: the rows a list names may leave the card, the keys and the ring may not. Mutants: the
    /// declaration left at the f16 rows, and the ring left out of it.
    #[test]
    fn latent_rooms_are_the_layers_own_bytes_in_the_form_they_are_kept_in() {
        let kv = KvLayout::of_visits(&looped(THREE_PASSES)).expect("the looped form is sized");
        let q8 = kv
            .with_latent_rooms(4)
            .with_latent_kv(KvSideFmt::Q8_0)
            .expect("32 values are whole blocks")
            .with_pass_rows(NonZeroU64::MIN);
        let rooms = q8.rooms().expect("declared");
        for (layer, held) in [100 * 42, 100 * 42, 100 * 42].into_iter().enumerate() {
            assert_eq!(rooms.bytes(layer, 100), q8.layer_bytes(layer, 100));
            assert_eq!(rooms.host_able(layer, 100), held, "layer {layer}");
        }
        let names = |l: usize| rooms.buffers(l).iter().map(|b| b.what).collect::<Vec<_>>();
        assert_eq!(names(0), [LATENT_ROOM, INDEX_ROOM]);
        assert_eq!(names(1), [LATENT_ROOM, INDEX_ROOM, LATENT_RING]);
        // At one position a looped layer holds its two rings of 8 rows whole.
        assert_eq!(rooms.bytes(2, 1), (1 + 16) * 42);
        // A prompt pass copies the largest layer's rows where pages of them may lie on the host.
        let machine = workstation::plan_on(workstation::A6000, 3);
        let copy = |host| {
            let kv = RoomPadded::new(&q8, &machine, None, host).with_stage_copy(&q8);
            kv.stage_position_bytes(100) - q8.stage_position_bytes(100)
        };
        assert_eq!([KvHost::Off, KvHost::Spill].map(copy), [0, (100 + 16) * 42]);
        let e = KvDefault::of(&q8).expect("rooms have a server default");
        assert_eq!(e, KvDefault::SERVER);
    }

    /// A latent row is quantized in whole blocks of the latent or refused by the layer and the
    /// format, and a looped layer whose later passes are not said to read the first's rows is
    /// refused rather than sized as one pass. Mutant: the refusal dropped, so its later passes' rows
    /// are missing from the plan.
    #[test]
    fn a_looped_latent_layer_without_its_banks_is_refused() {
        let kv = KvLayout::of([&latent(4, Source::Own(()), None)]).expect("sized");
        let e = kv
            .with_latent_kv(KvSideFmt::Q8_0)
            .expect_err("16 values are half a block")
            .to_string();
        assert!(e.contains("layer 0 kv format q8_0"), "{e}");
        let unsaid = LoopSpec {
            later_window: None,
            ..THREE_PASSES
        };
        let Err(PlacementError::Unimplemented(items)) = KvLayout::of_visits(&looped(unsaid)) else {
            panic!("a loop whose later passes' stores are not named was sized");
        };
        assert_eq!(items[0].layer, Some(1));
        assert!(
            items[0].feature.contains("a loop runs more than once"),
            "{items:?}"
        );
        // One pass is no loop.
        let once = LoopSpec {
            passes: 1,
            ..unsaid
        };
        assert!(KvLayout::of_visits(&looped(once)).is_ok());
    }

    /// A latent layer over a window of positions that compresses nothing, selects nothing and owns
    /// its rows holds them on the ring as a GQA window layer does: the same row of the latent and
    /// the key values (here 16 + 4 values, 40 B), `ring_rows` of them past the pad and every
    /// position under the plane. Only the Hy4 family builds one (its window layers; its sparse
    /// layers select and hold no window); the families whose latent layers reach this owner
    /// (GLM-5.3, K3, Mistral Large 4) write no window, so their bytes are the plane's. The caches
    /// a window layer would not size (a selector or another layer's rows beside it) stay refused by
    /// name in the test above. Mutant: the window dropped from the held layer, so the ring counts
    /// every position.
    #[test]
    fn a_latent_window_layer_holds_its_rows_on_the_ring() {
        let own = Source::Own(());
        let Mixer::Latent(base) = latent(4, own, None) else {
            unreachable!("a latent layer")
        };
        let windowed = Mixer::Latent(Latent {
            window: Some(8),
            ..base
        });
        let full = latent(4, own, None);
        let pad = ring_rows(8, u64::MAX);
        assert!(pad > 9, "the ring pad is past the 9-position case");
        let ring = KvLayout::of([&full, &windowed]).expect("a window latent layer is sized");
        let plane = ring.clone().with_rows(Rows::Plane);
        for kv in [&ring, &plane] {
            assert_eq!(kv.layer_bytes(0, 9), 9 * 40);
            assert_eq!(kv.layer_bytes(1, 9), 9 * 40);
        }
        let past = pad + 32;
        assert_eq!(ring.rows_at(1, past), pad);
        assert_eq!(plane.rows_at(1, past), past);
        assert_eq!(ring.layer_bytes(1, past), pad * 40);
        assert_eq!(plane.layer_bytes(1, past), past * 40);
        assert_eq!(ring.layer_bytes(0, past), past * 40);
    }

    /// A latent layer that compresses (here 16 latent values, a window of 8, a pool every 4
    /// positions) holds one f16 row of 32 B a position on a ring of its last 8 positions, one pooled
    /// row of 32 B every 4 positions with the open pool counted whole, and its gated compressor's
    /// state of the last 4 projections' values and scores of 16 f32, 512 B, whatever the context: at
    /// 3 positions the 8 ring rows (the ring is whole from the first position), 1 pool and the state
    /// (800 B), at 9 the 8 ring rows, 3 pools and the state (864 B), at 4,096 the 8 ring rows, 1,024 pools and the state (33,536 B), whatever the
    /// row choice. A compressing layer this owner does not size is refused by name: key values
    /// beside the latent, a compressor that scores nothing, one whose groups overlap, one another
    /// layer writes, a selector, another layer's rows. Mutants: the ring counted at every position,
    /// the ring cut at the context, the open pool dropped, the state left out.
    #[test]
    fn a_compressing_latent_layer_holds_its_ring_pools_and_state() {
        let own = Source::Own(());
        let compressor = Compressor {
            gated: true,
            ape: true,
            overlap: false,
        };
        let Mixer::Latent(base) = latent(0, own, None) else {
            unreachable!("a latent layer")
        };
        let with = |f: &dyn Fn(&mut Latent)| {
            let mut a = Latent {
                window: Some(8),
                compress: Some(Compress {
                    ratio: 4,
                    rows: Source::Own(compressor),
                }),
                ..base.clone()
            };
            f(&mut a);
            Mixer::Latent(a)
        };
        let sized = with(&|_| {});
        let ring = KvLayout::of([&sized]).expect("a compressing latent layer is sized");
        let plane = ring.clone().with_rows(Rows::Plane);
        for kv in [&ring, &plane] {
            assert_eq!(kv.layer_bytes(0, 3), 8 * 32 + 32 + 512);
            assert_eq!(kv.layer_bytes(0, 9), 8 * 32 + 3 * 32 + 512);
            assert_eq!(kv.layer_bytes(0, 4096), 8 * 32 + 1024 * 32 + 512);
            assert_eq!(kv.rows_at(0, 9), 8);
            assert_eq!(kv.rows_at(0, 3), 8);
        }
        assert_eq!(ring.stage_position_bytes(4096), 0);
        let refused = [
            with(&|a| a.pe = 4),
            with(&|a| {
                a.compress = Some(Compress {
                    ratio: 4,
                    rows: Source::Own(Compressor {
                        gated: false,
                        ..compressor
                    }),
                })
            }),
            with(&|a| {
                a.compress = Some(Compress {
                    ratio: 4,
                    rows: Source::Own(Compressor {
                        overlap: true,
                        ..compressor
                    }),
                })
            }),
            with(&|a| {
                a.compress = Some(Compress {
                    ratio: 4,
                    rows: Source::From(0),
                })
            }),
            with(&|a| {
                a.select = Some(stream(
                    12,
                    Source::Own(IndexKeys::FromInput { norm_eps: 1e-6 }),
                    None,
                ))
            }),
            with(&|a| a.cache = Source::From(0)),
        ];
        for (l, mixer) in refused.iter().enumerate() {
            match KvLayout::of([&sized, mixer]) {
                Err(PlacementError::Unimplemented(items)) => {
                    assert_eq!(items.len(), 1, "case {l}");
                    assert_eq!(items[0].layer, Some(1), "case {l}");
                }
                other => panic!("case {l}: {other:?}, not the refusal of layer 1"),
            }
        }
    }

    /// A latent layer whose store this owner does not size is refused by name with its layer: one
    /// that compresses with no window, one over a window that also selects or reads another layer's
    /// rows (the
    /// window layer this owner sizes owns its rows and selects nothing), a selector that is not the
    /// stream top-k or the gated pool, a stream top-k that ranks a candidate pool first and one
    /// whose keys are pooled from rows. Mutant: the candidate pool or the pooled keys sized as keys
    /// of the layer input, or the window arm taken by a layer that selects or reads rows.
    #[test]
    fn a_latent_layer_the_owner_does_not_size_is_refused() {
        let own = Source::Own(());
        let keys = Source::Own(IndexKeys::FromInput { norm_eps: 1e-6 });
        let compressor = Compressor {
            gated: true,
            ape: false,
            overlap: false,
        };
        let candidates = Candidates {
            source: 0,
            blocks: 4,
            block: 8,
        };
        let Mixer::Latent(base) = latent(4, own, None) else {
            unreachable!("a latent layer")
        };
        let with = |f: &dyn Fn(&mut Latent)| {
            let mut a = base.clone();
            f(&mut a);
            Mixer::Latent(a)
        };
        let refused = [
            with(&|a| {
                a.compress = Some(Compress {
                    ratio: 4,
                    rows: Source::Own(compressor),
                })
            }),
            with(&|a| {
                a.window = Some(8);
                a.select = Some(stream(12, keys, None));
            }),
            with(&|a| {
                a.window = Some(8);
                a.cache = Source::From(1);
            }),
            with(&|a| a.select = Some(stream(12, keys, Some(candidates)))),
            with(&|a| a.select = Some(stream(12, Source::Own(IndexKeys::FromRows), None))),
            with(&|a| {
                a.select = Some(stream(
                    12,
                    Source::Own(IndexKeys::Compressor(compressor)),
                    None,
                ))
            }),
            with(&|a| {
                a.select = Some(Selector::TokenPool {
                    heads: 2,
                    d: 12,
                    top_k: 8,
                    pool: 4,
                    rule: PoolRule::Learned { key_eps: 1e-6 },
                })
            }),
        ];
        for (l, mixer) in refused.iter().enumerate() {
            let plain = latent(4, own, None);
            match KvLayout::of([&plain, mixer]) {
                Err(PlacementError::Unimplemented(items)) => {
                    assert_eq!(items.len(), 1, "case {l}");
                    assert_eq!(items[0].layer, Some(1), "case {l}");
                }
                other => panic!("case {l}: {other:?}, not the refusal of layer 1"),
            }
        }
    }

    /// MiniMax-M3's cache at the released file's widths: 4 key heads of 128 are 2,048 B of f16 K and
    /// V a position on every one of 60 layers (122,880 B), and the 57 sparse layers (all but the
    /// first 3) keep an index key of 128 f16 values, 256 B, each (14,592 B). At 32,768 and 131,072
    /// positions the planes are 4,026,531,840 and 16,106,127,360 B and the index keys 478,150,656
    /// and 1,912,602,624 B [derived: 122,880 and 14,592 times the positions]. A dense layer keeps no
    /// index keys, and a layer past the model nothing. The stage keeps one rope table of the 64
    /// rotated values in f32 (256 B) a position, though the sparse layers' indexer rotates by the
    /// same rope, and one sink row of the index key's 128 f16 values (256 B) a position, which the
    /// 57 selecting layers share: 512 B. Mutant: the index keys on the dense layers, the index key
    /// at the plane's width, the indexer's rope a second table, or a sink row a selecting layer.
    #[test]
    fn the_m3_cache_is_the_released_files_bytes() {
        let rope = Some((5_000_000.0, 64));
        let mixers: Vec<Mixer> = (0..60)
            .map(|l| {
                let layer = gqa(4, (128, 128), None, rope);
                if l < 3 { layer } else { selecting(layer, 128) }
            })
            .collect();
        let kv = KvLayout::of(&mixers).expect("M3's layers are sized");
        let total = |ctx: u64| (0..64).map(|l| kv.layer_bytes(l, ctx)).sum::<u64>();
        for l in 0..3 {
            assert_eq!(kv.layer_bytes(l, 10), 10 * 2048, "layer {l}");
        }
        for l in [3, 30, 59] {
            assert_eq!(kv.layer_bytes(l, 10), 10 * (2048 + 256), "layer {l}");
        }
        assert_eq!(kv.layer_bytes(60, 10), 0);
        assert_eq!(total(1), 60 * 2048 + 57 * 256);
        assert_eq!(total(1), 122_880 + 14_592);
        assert_eq!(total(32_768), 4_026_531_840 + 478_150_656);
        assert_eq!(total(131_072), 16_106_127_360 + 1_912_602_624);
        assert_eq!(kv.stage_position_bytes(10), (64 * 4 + 128 * 2) * 10);
    }

    /// An index rotation of its own is one more table beside the layer's: the stage copies a table a
    /// distinct (base, dims) pair of the rotations the layers turn by, the selector's included.
    #[test]
    fn an_index_rotation_of_its_own_is_a_table_of_its_own() {
        let layer = selecting(gqa(1, (16, 8), None, Some((1e6, 4))), 12);
        let Mixer::Gqa(mut g) = layer else {
            panic!("a GQA layer");
        };
        let same = KvLayout::of([&Mixer::Gqa(g.clone())]).expect("sized");
        let Some(Selector::BlockMax { rope, .. }) = &mut g.select else {
            panic!("a block selector");
        };
        rope.base = 1e7;
        let own = KvLayout::of([&Mixer::Gqa(g)]).expect("sized");
        // Beside the tables, the selector's sink row: 12 f16 values a position.
        assert_eq!(same.stage_position_bytes(10), (4 * 4 + 12 * 2) * 10);
        assert_eq!(own.stage_position_bytes(10), (2 * 4 * 4 + 12 * 2) * 10);
    }

    /// The selector's sink: the head kernel appends a value row beside each index key to one
    /// plane every selecting layer shares, so the stage keeps the widest selector's key a position
    /// once, whatever the selecting layers' count, and a trunk that selects nothing keeps none.
    #[test]
    fn the_selectors_share_one_sink_row() {
        let rows = |mixers: &[Mixer]| {
            KvLayout::of(mixers)
                .expect("GQA layers are sized")
                .stage_position_bytes(10)
        };
        let plain = gqa(1, (16, 8), None, None);
        assert_eq!(rows(&[plain.clone(), plain.clone()]), 0);
        let one = [selecting(plain.clone(), 12), plain.clone()];
        assert_eq!(rows(&one), 12 * 2 * 10);
        let two = [selecting(plain.clone(), 12), selecting(plain, 16)];
        assert_eq!(rows(&two), 16 * 2 * 10);
    }

    /// A GQA layer whose selector this owner does not size (a pooled-token or a stream selector) or
    /// whose block selector sits beside a window is refused by name with its layer, never sized as
    /// a plain layer.
    #[test]
    fn a_selector_this_owner_does_not_size_is_refused_by_name() {
        let plain = gqa(1, (16, 8), None, None);
        let Mixer::Gqa(base) = gqa(1, (16, 8), None, None) else {
            panic!("a GQA layer");
        };
        let pooled = Mixer::Gqa(Gqa {
            select: Some(Selector::TokenPool {
                heads: 1,
                d: 12,
                top_k: 16,
                pool: 4,
                rule: PoolRule::Learned { key_eps: 1e-6 },
            }),
            ..base
        });
        let Mixer::Gqa(windowed) = selecting(gqa(1, (16, 8), None, None), 12) else {
            panic!("a GQA layer");
        };
        let windowed = Mixer::Gqa(Gqa {
            window: Some(8),
            ..windowed
        });
        for (mixer, words) in [
            (pooled, "a selector other than the block selector"),
            (windowed, "a block selector and a window"),
        ] {
            let err = KvLayout::of([&plain, &mixer]).expect_err("refused");
            let PlacementError::Unimplemented(items) = err else {
                panic!("{err:?}, not the unimplemented list");
            };
            assert_eq!(items.len(), 1, "{items:?}");
            assert_eq!(items[0].layer, Some(1));
            assert!(items[0].feature.contains(words), "{items:?}");
        }
    }

    /// A mixer whose store this owner does not size is refused by name with its layer, never read
    /// as a layer that holds nothing.
    #[test]
    fn a_mixer_with_no_sized_store_is_refused_by_name() {
        let mamba = Mixer::Mamba2(Mamba2 {
            d_inner: 8,
            d_state: 4,
            n_heads: 2,
            head_dim: 4,
            n_groups: 1,
            d_conv: 4,
            d_in_proj: 24,
        });
        let err = KvLayout::of([&gqa(1, (16, 8), None, None), &mamba]).expect_err("refused");
        let PlacementError::Unimplemented(items) = err else {
            panic!("{err:?}, not the unimplemented list");
        };
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].layer, Some(1));
        assert!(items[0].feature.contains("a Mamba-2 mixer"), "{items:?}");
    }

    /// A relative-position bias layer's stores are its visits': the published Mini's trunk (24
    /// stored layers, the core [6, 18) three passes, the windowless layers 5, 11, 17, 23, hidden
    /// 2304, 8 key heads of 128, 4 taps) holds a visit's K and V of 8·2·128 f16 values = 4,096 B a
    /// position and a conv state of (2·1,024 + 2·2,304)·3 f32 = 79,872 B whatever the context
    /// [derived from the published widths: the row is the key heads' key and value values, the
    /// state the reference's one recurrent buffer a cache slot]. A windowed visit holds its ring's
    /// rows, a windowless one every position; a core layer holds its 3 visits' stores, a stem or
    /// coda layer one. At 4,096 positions the trunk's 48 visits hold 40 windowed — the core's
    /// windowed layers' three each — of `ring_rows(1,024, 4,096)` = 1,536 rows (the window and a
    /// prompt batch, aligned) and 8 windowless of 4,096:
    /// 40·(1,536·4,096 + 79,872) + 8·(4,096·4,096 + 79,872) = 400,195,584 B on the ring, where a
    /// windowed visit holds its window and a prompt batch, aligned, and 809,140,224 B on the
    /// plane, where it holds every position. `KvLayout::of` refuses the mixer by name: its visits
    /// are the loop's.
    /// Mutants: a visit's state dropped, the core's visits not multiplied, the ring counted a
    /// visit.
    /// The published Mini's relative-position bias mixer (24 heads over 8 key heads of 128, 4
    /// taps), over `window` positions or none.
    fn mini_relbias(window: Option<u32>) -> Mixer {
        Mixer::RelBias(models::RelBias {
            heads: 24,
            kv_heads: 8,
            head_dim: 128,
            window,
            out_gate: models::OutGate::Proj,
            d_rel: 16,
            extent: 1024,
            qk_clip: 22.627_417,
            rel_clip: 8.0,
            log_floor: 8192,
            log_alpha: 0.1,
            taps: 4,
            dynamic: window.is_none(),
        })
    }

    /// The published Mini's trunk: 24 stored layers, the windowless 5, 11, 17 and 23, hidden 2304,
    /// the core [6, 18) three passes.
    fn mini_spec() -> models::ModelSpec {
        let layers: Vec<models::LayerSpec> = (0..24)
            .map(|l| models::LayerSpec {
                mixer: mini_relbias((l % 6 != 5).then_some(1024)),
                ffn: models::Ffn::Dense {
                    ff: 0,
                    act: models::Act::ReluSqr,
                },
                residual: models::Residual::Plain,
                extras: Vec::new(),
            })
            .collect();
        models::ModelSpec {
            arch: models::Arch::Inkling2,
            hidden: 2304,
            vocab: 201_024,
            ctx_train: 1_048_576,
            rms_eps: 1e-6,
            layers,
            mtp: Vec::new(),
            hc: None,
            engram: None,
            encoder: None,
            logit_epilogue: None,
            loop_: Some(models::LoopSpec {
                core_start: 6,
                core_end: 18,
                passes: 3,
                gate_rank: Some(64),
                damp: false,
                later_window: None,
            }),
            chat: models::ChatSpec {
                pre: "inkling2".to_string(),
                template: None,
                tools: None,
                reasoning: None,
            },
        }
    }

    #[test]
    fn a_relbias_layer_holds_its_visits_stores() {
        let (row, conv) = (
            8 * 2 * 128 * stores::F16_BYTES,
            (2 * 1024 + 2 * 2304) * 3 * 4,
        );
        assert_eq!((row, conv), (4_096, 79_872));
        let mut spec = mini_spec();
        let kv = KvLayout::of_visits(&spec).expect("the trunk is sized");
        let at = |l: usize, ctx| kv.layer_bytes(l, ctx);
        // A stem windowed layer, the stem's windowless layer 5, a core windowed layer's 3 visits,
        // a core windowless layer's (11), a coda layer's one.
        assert_eq!(at(0, 64), ring_rows(1024, 64) * row + conv);
        assert_eq!(at(5, 64), 64 * row + conv);
        assert_eq!(at(6, 64), 3 * (ring_rows(1024, 64) * row + conv));
        assert_eq!(at(11, 64), 3 * (64 * row + conv));
        assert_eq!(at(18, 64), ring_rows(1024, 64) * row + conv);
        assert_eq!(kv.layer_bytes(24, 64), 0);
        assert_eq!(kv.rows_at(6, 64), 3 * ring_rows(1024, 64));
        assert_eq!(kv.stage_position_bytes(64), 0, "no layer turns a rope");
        let whole = |plane: bool| {
            let kv = if plane {
                kv.clone().with_rows(Rows::Plane)
            } else {
                kv.clone()
            };
            (0..24).map(|l| kv.layer_bytes(l, 4096)).sum::<u64>()
        };
        assert_eq!(ring_rows(1024, 4096), 1_536);
        assert_eq!(
            whole(false),
            40 * (1_536 * row + conv) + 8 * (4096 * row + conv),
            "the ring term at 4,096 positions"
        );
        // On the plane a windowed visit holds every position, not its window: 48 visits of
        // 4,096 rows each.
        assert_eq!(whole(true), 48 * (4096 * row + conv), "the plane term");
        // The loopless trunk of the same layers visits every layer once.
        spec.loop_ = None;
        let plain = KvLayout::of_visits(&spec).expect("the trunk is sized");
        assert_eq!(plain.layer_bytes(6, 64), ring_rows(1024, 64) * row + conv);
        // The mixer alone does not name its visits: `of` refuses it by name.
        let err = KvLayout::of([&mini_relbias(Some(1024))]).expect_err("refused");
        let PlacementError::Unimplemented(items) = err else {
            panic!("{err:?}, not the unimplemented list");
        };
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].layer, Some(0));
        assert!(
            items[0].feature.contains("a relative-position bias mixer"),
            "{items:?}"
        );
    }

    /// The plan counts the ring the body builds for a verify window of `pass` rows when asked, and
    /// the reach alone otherwise: the Mini's 6,656 channels (2·1,024 + 2·2,304) at four taps are
    /// 79,872 B a visit counted by the reach (3 rows, as `of_visits` always counted them) and
    /// `(3 + pass)` rows of 26,624 B counted for the window: 718,848 B at 24 and 931,840 B at 32
    /// [derived: 26,624 = 6,656·4]. The 48 visits' conv then total 3,833,856 B by the reach,
    /// 34,504,704 B at 24 and 44,728,320 B at 32; the card's ring at the captured verify's 8 rows
    /// is 14,057,472 B [derived: 11 rows], 10,223,616 B past what the reach count holds, which
    /// this does not change. Only the conv term moves: the planes' rows and every other layer's
    /// hold are as before. Mutants: the window counted as the 8-row ring (292,864 B a visit), the
    /// reach counted besides the window, `pass` ignored.
    #[test]
    fn the_conv_state_counts_the_ring_a_wide_window_builds() {
        let spec = mini_spec();
        let per_visit = |kv: &KvLayout| {
            // A windowless stem layer's visit at one position: one row and the conv state.
            kv.layer_bytes(5, 1) - 4_096
        };
        let reach = KvLayout::of_visits(&spec).expect("the trunk is sized");
        assert_eq!(per_visit(&reach), 79_872);
        assert_eq!(
            per_visit(&KvLayout::of_visits_with_pass(&spec, None).expect("sized")),
            79_872,
            "no window asked is the reach's count"
        );
        for (pass, conv) in [(8, 292_864), (24, 718_848), (32, 931_840)] {
            let wide = KvLayout::of_visits_with_pass(&spec, Some(pass)).expect("sized");
            assert_eq!(per_visit(&wide), conv, "pass {pass}");
            // Everything but the conv state is the reach's layout's: the 40 windowed and 8
            // windowless visits of the trunk at 4,096 positions differ by the conv term alone.
            let whole = |kv: &KvLayout| (0..24).map(|l| kv.layer_bytes(l, 4096)).sum::<u64>();
            assert_eq!(
                whole(&wide) - whole(&reach),
                48 * (conv - 79_872),
                "pass {pass}"
            );
        }
        assert_eq!(48 * 79_872, 3_833_856);
        assert_eq!(48 * 718_848, 34_504_704);
        assert_eq!(48 * 931_840, 44_728_320);
        assert_eq!(48 * 292_864 - 48 * 79_872, 10_223_616);
    }

    /// A stack is card-routed when the common kernel table gives its type the entry this
    /// program's leg launches for its part, and not otherwise, for each body on the common leg
    /// ([`routed_rule`]): a Q6_K down is carded and a Q6_K gate or up is not; the 32-value downs
    /// other families run (Q8_0 and IQ4_NL) and the types with no row (the floats) keep
    /// their layer's experts on the host.
    // PIN(2026-10-11): card_runs now runs Q4_K/Q5_K through the common leg.
    // PIN(2026-10-11): the leg also runs IQ2_XS, IQ3_XXS and IQ4_XS (the raw-block entries of
    // `iq_sel.rs`), so those three are card-routed too.
    // PIN(2026-10-12): the leg also runs IQ3_S (`iq3_s_gate_up_sel`, `iq3_s_gemv_sel`), so it is
    // card-routed too.
    // PIN(2026-10-22): each part by its own arm. A Q6_K down (the leg's 128-value `_sel` launch)
    // is on the card beside a gate and up the gate·up arm runs; the leg launches no Q6_K gate·up. The
    // 32-value downs (Q8_0, IQ4_NL) stay off: these bodies' leg buffers hold the 128-value form
    // alone. Mutants: the down arm read through `card_runs` (Q6_K's down is `None`); the down arm
    // read through `card_down_runs` (Q8_0's down is carded).
    #[test]
    fn only_the_stacks_the_leg_runs_are_card_routed() {
        let rules = [Program::Mimo2Body, Program::Solar2Body].map(|p| {
            let RoutedRule::Leg { gate_up, down, .. } = routed_rule(p) else {
                panic!("{p:?}: a leg rule");
            };
            (p, gate_up, down)
        });
        // Each part's format, the same under every body's rule.
        let arms = |ty: GgmlType| {
            let parts: Vec<_> = rules
                .iter()
                .map(|(_, gate_up, down)| (gate_up(ty), down(ty)))
                .collect();
            assert!(parts.windows(2).all(|w| w[0] == w[1]), "{ty}: {rules:?}");
            parts[0]
        };
        let k = Some(CardFormat::KQuant);
        for ty in [
            GgmlType::MXFP4,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::IQ2_XS,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
            GgmlType::Q1_0,
            // PIN(2026-12-31): Q2_K left the types with no row and Q3_K the downs with no gate·up
            // (`q2_k_gate_up_sel`, `q2_k_gemv_sel`, `q3k_gate_up_sel`).
            GgmlType::Q2_K,
            GgmlType::Q3_K,
        ] {
            assert_eq!(arms(ty), (k, k), "{ty}");
        }
        assert_eq!(arms(GgmlType::Q6_K), (None, k), "a down and no gate·up");
        // PIN(2026-12-31): Q2_0 with a gate·up (`q2_0_gate_up_sel`); its down is a 32-value one.
        assert_eq!(arms(GgmlType::Q2_0), (k, None), "a gate·up and no down");
        for ty in [
            GgmlType::Q8_0,
            GgmlType::IQ4_NL,
            GgmlType::F32,
            GgmlType::BF16,
        ] {
            assert_eq!(arms(ty), (None, None), "{ty}");
        }
    }

    /// The minimax-m3 body carries its routed parts by glm5next's planes arms: its leg buffers
    /// hold the form each card layer's down reads, NVFP4 in its planes among them. Mutant: the
    /// body left on the common leg (a 32-value down never carded).
    #[test]
    fn the_minimax_body_routes_by_the_planes_arms() {
        let arms = |p| {
            let RoutedRule::Leg { gate_up, down, .. } = routed_rule(p) else {
                panic!("{p:?}: a leg rule");
            };
            (gate_up, down)
        };
        let (mm_gu, mm_down) = arms(Program::MiniMaxM3Body);
        let (glm_gu, glm_down) = arms(Program::Glm5nextBody);
        for id in 0..64u32 {
            let ty = GgmlType::from_u32(id);
            assert_eq!((mm_gu(ty), mm_down(ty)), (glm_gu(ty), glm_down(ty)), "{ty}");
        }
        for ty in [GgmlType::NVFP4, GgmlType::NVFP4_ROWS, GgmlType::Q8_0] {
            assert_eq!((mm_gu(ty), mm_down(ty)), (glm_gu(ty), glm_down(ty)), "{ty}");
        }
        assert!(
            mm_down(GgmlType::Q8_0).is_some(),
            "a 32-value down is carded"
        );
    }

    /// A host room under the host experts' need is refused by name: the need, the bytes the plan
    /// pages, the room the plan was made at, and the engine that serves no NVMe expert tier.
    #[test]
    fn a_room_under_the_host_need_is_refused_by_name() {
        let err = PlaceError::NoNvmeTier {
            paged: 1_073_741_824,
            need: 150_000_000_000,
            room: "; the plan was made at a reading of 149000000000 B (plan room 149000000000 B)"
                .to_owned(),
            engine: "MiMo",
        };
        assert_eq!(
            err.to_string(),
            "the host need 150000000000 B passes the room, so the plan pages 1073741824 B of \
             routed experts to the NVMe expert tier; the plan was made at a reading of \
             149000000000 B (plan room 149000000000 B), and the MiMo engine serves no NVMe \
             expert tier; free host memory (the room is the host's available bytes, or \
             BLOOMERY_HOST_ROOM where set)"
        );
    }

    /// The planned ring forms: a role is the grouped GEMM's form where any routed layer's type reads
    /// it (M3.1's i-quant GGUF), the 32-value form where every layer's does (NVFP4, Q8_0), and a
    /// layer no route GEMM reads (an F32 header) or with no stacks adds nothing. Mutants: the
    /// first layer's forms alone, a layer with no route GEMM read as the grouped form.
    #[test]
    fn a_ring_pass_is_planned_in_its_stacks_largest_forms() {
        let model = |types: &[(usize, GgmlType, GgmlType)]| ModelTensors {
            tensors: types
                .iter()
                .flat_map(|&(l, gu, d)| {
                    let [g, u, dn] = crate::arch::names::routed_stacks(l);
                    [(g, gu), (u, gu), (dn, d)]
                })
                .map(|(name, ty)| ModelTensor {
                    name,
                    shard: 0,
                    layer: None,
                    role: Role::RoutedExperts,
                    ty,
                    dims: Vec::new(),
                    file_bytes: 0,
                    gathered_rows: None,
                })
                .collect(),
            layers: 4,
            experts: 8,
            experts_used: 2,
            bf16_words: |_| false,
            dense_slab: None,
        };
        let planned = |types: &[(usize, GgmlType, GgmlType)]| {
            ring_forms_planned(&model(types), crate::arch::names::routed_stacks)
        };
        let grouped = RingForms {
            gate_up32: false,
            down32: false,
        };
        assert_eq!(
            planned(&[(1, GgmlType::IQ2_XS, GgmlType::IQ3_XXS)]),
            grouped
        );
        assert_eq!(
            planned(&[
                (0, GgmlType::Q8_0, GgmlType::Q8_0),
                (2, GgmlType::IQ2_XS, GgmlType::IQ4_XS)
            ]),
            grouped
        );
        assert_eq!(
            planned(&[
                (0, GgmlType::Q8_0, GgmlType::IQ3_XXS),
                (1, GgmlType::Q8_0, GgmlType::Q8_0)
            ]),
            RingForms {
                gate_up32: true,
                down32: false
            }
        );
        assert_eq!(
            planned(&[(0, GgmlType::Q8_0, GgmlType::Q8_0)]),
            RingForms::BLOCKS32
        );
        assert_eq!(
            planned(&[(0, GgmlType::F32, GgmlType::F32)]),
            RingForms::BLOCKS32
        );
        assert_eq!(planned(&[]), RingForms::BLOCKS32);
    }

    /// The checkpoints of a recurrent body are pinned at the load whatever its calls take, so the plan
    /// counts them out of the host's headroom, by the context: 6 marks of a call over the ledger's
    /// 262,144 + 131,072 positions and one slot more, a mark every 65,536 [derived].
    #[test]
    fn a_plan_counts_the_checkpoints_its_body_pins() {
        use crate::arch::ling33::fixture::header::{file, released};
        let read = PlanInputs::<crate::arch::ling33::hparams::Hparams>::read(&file(
            "checkpoint-host",
            &released(),
        ));
        let mut inputs = read.expect("reads");
        inputs.room = (u64::MAX, HostRead::Given);
        let machine = workstation::plan_gate(inputs.model.layers);
        let host = |inputs: &PlanInputs<_>, ctx| {
            let plan = inputs.plan(&machine, ctx, &PlanLevers::default());
            let host = plan.expect("plans").host;
            (host.prompt_bytes, host.headroom_bytes)
        };
        let point = 332_379_648;
        let without = host(&inputs, 262_144);
        inputs.prompt_host = 5;
        inputs.checkpoints = Some(CheckpointHost {
            price: Price {
                point_bytes: point,
                every: 65_536,
            },
            past: 131_072,
        });
        let with = host(&inputs, 262_144);
        assert_eq!((without.0, with.0), (0, 7 * point + 5));
        assert_eq!(without.1 - with.1, i128::from(7 * point + 5));
        assert_eq!(host(&inputs, 65_536).0, 4 * point + 5);
    }

    /// One pass reads every layer's stacks where each one's gate and up are of one type and all of them
    /// in one form. Mutant: a gate's type taken for its up's.
    #[test]
    fn a_ring_pass_over_every_layer_reads_one_form() {
        use GgmlType::{IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, Q3_K, Q8_0};
        let low = [IQ2_XXS, IQ2_XXS, Q3_K];
        let one = RingForms::of(IQ2_XXS, Q3_K);
        assert!(one.is_some());
        assert_eq!(RingForms::shared(&[low, low]), one);
        assert_eq!(RingForms::shared(&[low, [IQ2_S, IQ2_XS, IQ2_XS]]), None);
        assert_eq!(RingForms::shared(&[[IQ2_XXS, IQ1_M, Q3_K]]), None);
        assert_eq!(RingForms::shared(&[low, [Q8_0; 3]]), None);
        assert_eq!(RingForms::shared(&[]), None);
    }

    /// The refusals of a hybrid plan the host's room asks a smaller context for, as every
    /// family sharing this error reads them: the K/V pages past the room
    /// ([`PlacementError::KvHostOverHost`]) and the experts paged to a tier the body does not
    /// serve ([`PlaceError::NoNvmeTier`]), each a short host, so a set context over them is
    /// `DoesNotFit` and the default steps down to the largest that holds; any other refusal is
    /// the plan's own. FAIL-first: `short` with the card's reading alone leaves the pages'
    /// refusal the seat's error at the first ask, for both asks.
    #[test]
    fn a_host_short_asks_a_smaller_context() {
        use crate::placement::ctx_ask::{
            Ask, AskError, Limit, PlanRefusal, Rule, Short, Side, Steps, choose, probe_of,
        };
        const PER_POS: u64 = 10;
        const ROOM: u64 = 40 * 1024;
        const STEPS: Steps = Steps {
            floor: 1024,
            step: 1024,
        };
        const LIMIT: Limit = Limit {
            positions: 16 * 1024,
            source: "trained",
        };
        let pages = |c: u64| {
            PlaceError::Placement(PlacementError::KvHostOverHost {
                lever: KvHost::Spill,
                bytes: c * PER_POS,
                headroom: ROOM,
            })
        };
        // The pages hold up to `ROOM / PER_POS` = 4,096 positions.
        let plan_at = |c: u64| {
            probe_of(if c * PER_POS <= ROOM {
                Ok(c)
            } else {
                Err(pages(c))
            })
        };
        assert_eq!(
            pages(8192).short(),
            Some(Short {
                on: Side::Host,
                need: 8192 * PER_POS,
                room: ROOM
            })
        );
        assert_eq!(pages(8192).card_short(), None);
        let paged = PlaceError::NoNvmeTier {
            paged: 6,
            need: 10,
            room: String::new(),
            engine: "e",
        };
        assert_eq!(
            paged.short(),
            Some(Short {
                on: Side::Host,
                need: 10,
                room: 4
            })
        );
        assert!(PlaceError::CtxZero.short().is_none());
        let AskError::DoesNotFit { short, largest, .. } =
            choose(Ask::Set { total: 16 * 1024 }, 1, LIMIT, STEPS, plan_at)
                .err()
                .expect("the set context is over the room")
        else {
            panic!("a set context over the host room is DoesNotFit");
        };
        assert_eq!((short.on, largest), (Side::Host, Some(4096)));
        let chosen = choose(Ask::Default, 1, LIMIT, STEPS, plan_at)
            .expect("the default steps down to the pages the host holds");
        assert_eq!(chosen.slot_ctx, 4096);
        assert!(
            matches!(chosen.rule, Rule::Fitted { from, short } if from == 16 * 1024 && short.on == Side::Host),
            "fitted from the target on the host"
        );
    }

    /// The NVMe expert tier's floor over the host room is a short host on the hybrid body too, as
    /// it is on every other family's: [`PlanInputs::plan_with_slots`] splits the tier first (a room
    /// under the tier's floor is [`PlacementError::HostRoomFloor`], the only host refusal of a
    /// body that serves the tier: the tiered and inkling2 seats) and tests
    /// [`PlaceError::NoNvmeTier`] after it (a room over the floor and under the host need), so a
    /// family that read one of the two would step an unset context down at one room and refuse it
    /// at the other. FAIL-first: `short` read as the body's own two arms and the common ones
    /// without the floor (the floor's refusal is `None`, so the first probe at the model's limit
    /// ends the start as the plan's error and the search never runs).
    #[test]
    fn the_nvme_tier_floor_is_a_short_host_on_the_hybrid_body() {
        use crate::placement::ctx_ask::{Ask, Limit, Rule, Steps, choose, probe_of};
        const ROOM: u64 = 100 * 1024;
        const PER_POS: u64 = 10;
        const STEPS: Steps = Steps {
            floor: 1024,
            step: 1024,
        };
        const LIMIT: Limit = Limit {
            positions: 64 * 1024,
            source: "trained",
        };
        let floor_at = |c: u64| {
            PlaceError::Placement(PlacementError::HostRoomFloor {
                room: ROOM,
                floor: c * PER_POS,
                base: 0,
                layer: 0,
                need: c * PER_POS + ROOM,
                arena: None,
            })
        };
        assert_eq!(
            floor_at(8192).short(),
            Some(Short {
                on: Side::Host,
                need: 8192 * PER_POS,
                room: ROOM
            })
        );
        // The floor's arena and draft readings stay no context's: not short.
        let arena = PlaceError::Placement(PlacementError::NvTierArena {
            arena: 9,
            room: 16,
            floor: 8,
        });
        assert_eq!(arena.short(), None);
        let plan_at = |c: u64| {
            probe_of(if c * PER_POS <= ROOM {
                Ok(c)
            } else {
                Err(floor_at(c))
            })
        };
        // The room holds 10,240 positions at the floor's bytes, so the largest step is 10,240.
        let chosen = choose(Ask::Default, 1, LIMIT, STEPS, plan_at)
            .expect("the default steps down to the largest context the floor holds");
        assert_eq!(chosen.slot_ctx, 10 * 1024);
        assert!(
            matches!(chosen.rule, Rule::Fitted { from, short } if from == 64 * 1024 && short.on == Side::Host),
            "fitted from the target on the host"
        );
    }
}
