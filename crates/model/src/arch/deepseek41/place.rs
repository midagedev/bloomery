//! A DeepSeek-V4.1 or V4 file planned onto a machine: the one path from the
//! file's headers to a plan that keeps its invariants. The hyperparameters
//! ([`Hparams`]), every tensor's role ([`roles::classify`]), the typed model
//! description ([`ModelSpec`]) and each layer's KV bytes ([`KvLayout`]) are
//! read once ([`PlanInputs::read`]), and a file with a feature the engine does
//! not run yet is refused there, every such feature listed by the coverage
//! check ([`PlanInputs::unimplemented`]); the caller lays its machine
//! out for the model's layers; then the placement and its invariants
//! ([`PlanInputs::plan`]). The engine's entry and the load gates all take this
//! path, so they refuse the same file for the same reason, in the same order.
//! [`PlanInputs::describe`] is the same read without that refusal, for what
//! only describes a file (its inventory gate).

use std::num::NonZeroUsize;
use std::ops::Range;

use bloomery_placement::slots::{SeqTerms, Stores};
use gguf::Split;
use models::ModelSpec;

use super::batch::{BatchShape, bulk_host_bytes, bulk_most, bulk_room, prompt_parts};
use super::hparams::Hparams;
use super::kv::KvLayout;
use super::{roles, spec};
use crate::arch::coverage;
use crate::arch::place_hybrid;
use crate::placement::accepts::{Program, routed_rule};
use crate::placement::ctx_ask::PlanRefusal;
use crate::placement::heads::{HeadLayout, model_row_heads};
use crate::placement::workstation::{self, HostRead, TierBatchBytes};
use bloomery_levers::KvHost;
use runtime::stores::Class;

use crate::placement::{
    self, Card, KvBytes, Machine, ModelTensors, PlacementError, Plan, PlanLevers, Role,
    Unimplemented, Violation, checked_beside, joined,
};

/// The rows of the body's widest pass: the pair pass, a row a slot of two slots (the card
/// body's `PAIR_ROWS`).
pub const PASS_ROWS: usize = 2;

/// The heads a load of `slots` resident sequences of `model` makes past the load's own on stage
/// card `card` ([`model_row_heads`]: the body writes a head a row, under its RMS final norm), in
/// the card's allocator's bytes: on the card that carries the head, a pass of two slots' rows
/// ([`PASS_ROWS`]) writes row 2's head; one slot makes none, and another card none. The plan
/// holds them in the card's prompt term beside the prompt batch.
pub fn pass_heads_bytes(
    model: &ModelTensors,
    card: &Card,
    slots: usize,
) -> Result<u64, PlacementError> {
    if !card.head || slots < 2 {
        return Ok(0);
    }
    let parts = model_row_heads(model, true, HeadLayout::PerRow, 1..=PASS_ROWS)?;
    Ok(parts.card_bytes(card.granule_bytes))
}

/// What a plan of a V4.1 or V4 file is made from, read from its headers.
#[derive(Debug)]
pub struct PlanInputs {
    /// The file's hyperparameters.
    pub hp: Hparams,
    /// Every tensor with its role, and the model's layer and expert counts.
    pub model: ModelTensors,
    /// The typed model description the coverage check reads.
    pub spec: ModelSpec,
    /// Each layer's cache and compressor bytes.
    pub kv: KvLayout,
    /// The host's available bytes when the inputs were read, with the
    /// reading that decided ([`workstation::host_available_read`]): the
    /// routed experts the room cannot hold follow it to the NVMe tier
    /// ([`placement::expert_nvme_tier`]). The engram row tables are on the
    /// NVMe tier by their role at any room, so no row-table tier runs here. A
    /// gate that plans an arm by a room of its own sets it, read
    /// [`HostRead::Given`].
    ///
    /// The effective room is [`Plan::plan_at`]'s: the reading's plan room,
    /// capped by the machine's host room and unified pool.
    pub room: (u64, HostRead),
    /// The arena's bytes `BLOOMERY_NVTIER_BYTES` gave the split dial
    /// ([`workstation::nvtier_arena_given`]), `None` unset; the split takes it
    /// as its `given`. A gate that plans an arm by an arena of its own sets it.
    pub arena: Option<u64>,
    /// The page a host-capable room takes on the stage card (`bloomery_gpu::host_page`), which
    /// a plan under `BLOOMERY_KV_HOST` `spill` or `all` counts the selected rows' host bytes
    /// at; `None` where no binary read it, a plan under either word refused by name.
    pub kv_host_page: Option<u64>,
    /// Positions a bulk prompt pass holds (`BLOOMERY_PREFILL_BULK`), whose
    /// group and buffers the prompt term counts; 0 without one, as read. A
    /// binary states its load's before it plans, the unset lever's too.
    pub prompt_bulk: usize,
    /// The bulk pass's span ([`super::batch::BulkRoom::span`]) is lent by the
    /// card's experts for the length of a call, and the plan counts none of
    /// it, only the tables the load keeps: a load whose residency machine holds
    /// the experts' slots. The pass's host half is counted either way
    /// ([`PlanInputs::prompt_host_bytes`]).
    pub prompt_bulk_lent: bool,
}

/// The expert tier's prompt-batch bytes plan (b′) reserves for a file of
/// hyperparameters `hp` (`workstation::plan_bp`): blocks of the host union's
/// [`crate::moe::UNION_MAX_COLS`] columns of rows of `n_embd`, routed to
/// `n_used` experts of `ff` rows, over `n_layer` layers of `n_expert`
/// experts — the sizes the tier's staging and its block's GEMM scratch are
/// allocated at ([`workstation::tier_batch_bytes`]).
#[must_use]
pub fn tier_batch(hp: &Hparams) -> TierBatchBytes {
    workstation::tier_batch_bytes(
        hp.n_embd as u64,
        hp.experts.ff as u64,
        hp.experts.n_used as u64,
        crate::moe::UNION_MAX_COLS as u64,
        (hp.n_layer as u64, hp.experts.n_expert as u64),
    )
}

/// Why a plan was refused.
#[derive(Debug, thiserror::Error)]
pub enum PlaceError {
    /// The placement could not be built.
    #[error("{0}")]
    Placement(#[from] PlacementError),
    /// The plan was built and breaks these invariants, every one of them.
    #[error("the plan breaks its invariants: {}", joined(.0))]
    Broken(Vec<Violation>),
    /// A stage card whose plan leaves less beside it than its prompt batch
    /// takes ([`PlanInputs::prompt_reserve_bytes`]): the dense granules, the
    /// cache, context, scratch, reserves and margin already pass what the
    /// card holds less it, so no expert placement makes room.
    #[error(
        "card {card}: the prompt batch takes {batch} B, and the plan leaves {left} B beside its \
         dense granules, cache, context, scratch, reserves and margin ({short} B short)"
    )]
    BatchOver {
        card: String,
        batch: u64,
        left: u64,
        short: u64,
    },
}

impl PlanRefusal for PlaceError {
    fn placement(&self) -> Option<&PlacementError> {
        match self {
            Self::Placement(e) => Some(e),
            Self::Broken(_) | Self::BatchOver { .. } => None,
        }
    }

    fn violations(&self) -> Option<&[Violation]> {
        match self {
            Self::Broken(v) => Some(v),
            Self::Placement(_) | Self::BatchOver { .. } => None,
        }
    }
}

impl PlanInputs {
    /// `split`'s hyperparameters, then its tensors' roles, then its
    /// description, then its layers' KV bytes, the first that fails being the
    /// error; then the file is refused if it has a feature the engine does
    /// not run yet ([`PlacementError::Unimplemented`], every one listed).
    pub fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        let inputs = PlanInputs::describe(split)?;
        let missing = inputs.unimplemented();
        if missing.is_empty() {
            Ok(inputs)
        } else {
            Err(PlacementError::Unimplemented(missing))
        }
    }

    /// [`PlanInputs::read`] without the refusal of unimplemented features: the
    /// file as it is, for a reader that only describes it, and the host's
    /// room ([`workstation::host_available_read`]) and the arena's given
    /// bytes, a room that cannot be read refused by name. The room is read
    /// after the file's description, through the same steps as
    /// [`PlanInputs::describe_in`].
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

    /// The file's hyperparameters, roles, spec and KV layout, then the room
    /// `room` gives, then the arena, the first that fails being the error.
    fn describe_with(
        split: &Split,
        room: impl FnOnce() -> Result<(u64, HostRead), PlacementError>,
    ) -> Result<PlanInputs, PlacementError> {
        let hp = Hparams::read(split)?;
        let model = roles::classify(split, &hp)?;
        let spec = spec::spec_of(&hp, &model, spec::chat(split)?)?;
        let kv = KvLayout::from_file(split, &hp)?;
        let room = room()?;
        let arena = workstation::nvtier_arena_given().map_err(PlacementError::HostRoom)?;
        Ok(PlanInputs {
            hp,
            model,
            spec,
            kv,
            room,
            arena,
            kv_host_page: None,
            prompt_bulk: 0,
            prompt_bulk_lent: false,
        })
    }

    /// Every feature of the file the engine does not run yet, layer by layer
    /// in layer order, then the tensor formats, then the model-wide ones
    /// ([`coverage::check`]). Empty for a file the chain runs whole.
    pub fn unimplemented(&self) -> Vec<Unimplemented> {
        coverage::check(&self.spec, &self.model)
    }

    /// The placement of the file on `machine` at `ctx_max` positions under
    /// the placement's `levers`, refused when it cannot be built or breaks an
    /// invariant: the plan of one resident sequence
    /// ([`PlanInputs::plan_with_slots`]).
    pub fn plan<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
    ) -> Result<Plan<'a>, PlaceError> {
        self.plan_with_slots(machine, ctx_max, levers, NonZeroUsize::MIN)
    }

    /// The placement of a load that serves `slots` resident sequences of
    /// `ctx_max` positions each: every layer's cache counted `slots` times on
    /// its card and every ring shadow `slots` times on the host
    /// ([`SeqTerms::slots_of`] over [`PlanInputs::seq_terms`]), refused as
    /// [`PlanInputs::plan`] refuses. A sequence holds nothing beside its
    /// stores, so the card's kv class is `slots` sequences' stores.
    pub fn plan_with_slots<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
        slots: NonZeroUsize,
    ) -> Result<Plan<'a>, PlaceError> {
        self.plan_beside_prompt(machine, ctx_max, levers, slots, None)
    }

    /// Lower explicit node-owned expert ranges through the common placement owner.
    pub fn plan_nodes<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
        owned: &[u64],
    ) -> Result<Plan<'a>, PlaceError> {
        self.plan_beside_prompt(machine, ctx_max, levers, NonZeroUsize::MIN, Some(owned))
    }

    /// The plan with the host half of a bulk prompt pass counted
    /// ([`PlanInputs::prompt_host_bytes`]), or without it where only that
    /// refuses the load: such a load's prompts run in the default groups, for
    /// the plan counts no host memory for a pass (`HostTotals::prompt_bytes`).
    fn plan_beside_prompt<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
        slots: NonZeroUsize,
        owned: Option<&[u64]>,
    ) -> Result<Plan<'a>, PlaceError> {
        let prompt = self.prompt_host_bytes(machine, ctx_max);
        match self.plan_slots_nodes(machine, ctx_max, levers, (slots, prompt), owned) {
            Err(_) if prompt > 0 => {
                self.plan_slots_nodes(machine, ctx_max, levers, (slots, 0), owned)
            }
            plan => plan,
        }
    }

    /// The host bytes the largest bulk prompt pass of a load of `ctx_max`
    /// positions makes ([`bulk_host_bytes`], [`bulk_most`]), a stage card its
    /// own: 0 without a pass, or beside an expert tier, whose load runs none.
    #[must_use]
    pub fn prompt_host_bytes(&self, machine: &Machine, ctx_max: u64) -> u64 {
        if self.prompt_bulk == 0 || machine.expert_tiers().next().is_some() {
            return 0;
        }
        let ctx = usize::try_from(ctx_max).unwrap_or(usize::MAX);
        let rows = bulk_most(self.prompt_bulk, ctx);
        machine
            .cards
            .iter()
            .map(|c| self.widest_expert_bytes(&c.layers))
            .filter(|&widest| widest > 0)
            .map(|widest| bulk_host_bytes(&self.hp, widest, rows))
            .sum()
    }

    fn plan_slots_nodes<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
        (slots, prompt): (NonZeroUsize, u64),
        owned: Option<&[u64]>,
    ) -> Result<Plan<'a>, PlaceError> {
        let kv = self.seq_terms().slots_of(slots.get() as u64);
        let rule = routed_rule(Program::Deepseek41Chain);
        let tiered = machine.expert_tiers().next().is_some();
        let fronts = machine
            .cards
            .iter()
            .map(|c| {
                Ok::<_, PlacementError>(
                    self.prompt_reserve_bytes(c, ctx_max, tiered)?
                        + pass_heads_bytes(&self.model, c, slots.get())?,
                )
            })
            .collect::<Result<Vec<u64>, _>>()?;
        let reserve = fronts.iter().copied().max().unwrap_or(0);
        let plan = placement::plan_in_pool(machine, levers, |levers| {
            let mut plan = placement::nodes::loaded_routed(
                &self.model,
                machine,
                ctx_max,
                &kv,
                levers,
                rule,
                reserve,
                owned,
            )?;
            // Each stage card's prompt batch is reserved out of its expert
            // budget above and is a term of its count, so the first prompt's
            // reading holds it.
            for (t, &front) in plan.cards.iter_mut().zip(&fronts) {
                t.grow_prompt(front);
            }
            // The selected rows' pages that sit on the host come out of the host room the
            // plan was made at, before the NVMe tier's split reads it.
            let host =
                self.kv_host_bytes(ctx_max, slots.get() as u64, levers.kv_host, plan.kv_floor)?;
            if host > 0 {
                let at_floor = match plan.kv_floor {
                    Some(f) => {
                        self.kv_host_bytes(f, slots.get() as u64, levers.kv_host, Some(f))?
                    }
                    None => host,
                };
                plan.kv_host_planes(host, at_floor)?;
            }
            if prompt > 0 {
                plan.host_prompt(prompt);
            }
            let room = plan.plan_at(&self.room);
            placement::expert_nvme_tier(&mut plan, room, self.arena)?;
            Ok(plan)
        })?;
        // The batches stay beside the plan's terms (`refuse_reserve` holds each
        // to its card), so a unified pool counts them beside them.
        let plan = checked_beside(plan, fronts.iter().sum()).map_err(PlaceError::Broken)?;
        for ((card, t), &front) in machine.cards.iter().zip(&plan.cards).zip(&fronts) {
            let limit = plan.usable_bytes(card).saturating_sub(card.margin_bytes);
            place_hybrid::refuse_reserve(
                card,
                t.bytes_beside_prompt(),
                limit,
                front,
                |card, batch, left, short| PlaceError::BatchOver {
                    card,
                    batch,
                    left,
                    short,
                },
            )?;
        }
        Ok(plan)
    }

    /// The card bytes the plan counts on stage card `card` for a load of
    /// the file at `ctx_max` positions, with an expert tier or not
    /// (`tiered`): its prompt batch's parts over the card's layers at the
    /// plan's levers ([`prompt_parts`], [`BatchShape::planned`]), rounded
    /// per buffer as the card's allocator takes them at its granule
    /// ([`Parts::card_bytes`](crate::placement::parts::Parts::card_bytes)).
    /// The plan reserves it out of the card's expert budget and counts it as
    /// the card's prompt term
    /// ([`CardTotals::grow_prompt`](crate::placement::CardTotals::grow_prompt));
    /// the card body holds the buffers it makes to the same parts.
    pub fn prompt_reserve_bytes(
        &self,
        card: &Card,
        ctx_max: u64,
        tiered: bool,
    ) -> Result<u64, PlacementError> {
        let ctx = usize::try_from(ctx_max).map_err(|_| PlacementError::Metadata {
            key: "ctx_max".to_owned(),
            detail: format!("{ctx_max} positions pass usize"),
        })?;
        let shape = BatchShape::planned(&self.hp, card.layers.clone(), ctx, tiered);
        if self.prompt_bulk == 0 {
            return Ok(prompt_parts(&shape)?.card_bytes(card.granule_bytes));
        }
        let widest = self.widest_expert_bytes(&card.layers);
        let room = bulk_room(&shape, widest, self.prompt_bulk)?;
        let kept = match self.prompt_bulk_lent {
            true => room.kept,
            false => room.kept.bytes_buffer(room.span),
        };
        Ok(room.batch.with_part(kept).card_bytes(card.granule_bytes))
    }

    /// The bytes of one routed expert in the widest of `layers`: its share of
    /// the layer's routed stacks.
    fn widest_expert_bytes(&self, layers: &Range<usize>) -> u64 {
        let stacks = |l: usize| -> u64 {
            self.model
                .tensors
                .iter()
                .filter(|t| t.layer == Some(l) && t.role == Role::RoutedExperts)
                .map(|t| t.file_bytes)
                .sum()
        };
        let most = layers.clone().map(stacks).max().unwrap_or(0);
        most.div_ceil(self.model.experts.max(1))
    }

    /// The host bytes the selected rows ([`Class::Host`] buffers of the layout's rooms) take
    /// over `slots` sequences under the lever word `host`, each run rounded to whole pages of
    /// the host-capable room's page ([`PlanInputs::kv_host_page`]): none under `off`; every
    /// row at the cap under `all`; under `spill` the pages past the floor the plan spreads
    /// its experts at (`floor`, none when the cache is planned whole), which a session that
    /// grows to the cap may spill, so no growth meets a host refusal mid-session.
    pub fn kv_host_bytes(
        &self,
        ctx_max: u64,
        slots: u64,
        host: KvHost,
        floor: Option<u64>,
    ) -> Result<u64, PlacementError> {
        if host == KvHost::Off {
            return Ok(0);
        }
        let page = self.kv_host_page.ok_or_else(|| PlacementError::Metadata {
            key: "BLOOMERY_KV_HOST".to_owned(),
            detail: "the page a host-capable room takes was not read; a binary that plans under \
                     the lever reads it once (gpu's host_page) and sets PlanInputs::kv_host_page"
                .to_owned(),
        })?;
        let rooms = self.kv.rooms().ok_or_else(|| PlacementError::Metadata {
            key: "the stores' rooms".to_owned(),
            detail: "this layout declares none".to_owned(),
        })?;
        let on_host = |class: Class| (class == Class::Host).then_some(page);
        let past = || PlacementError::Metadata {
            key: "the K/V rows on the host".to_owned(),
            detail: "the selected rows' bytes over the resident slots pass u64".to_owned(),
        };
        let paged = |at: u64| -> Result<u64, PlacementError> {
            (0..rooms.layers())
                .try_fold(0u64, |sum, l| sum.checked_add(rooms.paged(l, at, on_host)))
                .ok_or_else(past)
        };
        let held = match (host, floor) {
            (KvHost::Off, _) | (KvHost::Spill | KvHost::Experts, None) => 0,
            (KvHost::Spill | KvHost::Experts, Some(floor)) => {
                paged(ctx_max)?.saturating_sub(paged(floor)?)
            }
            (KvHost::All, _) => paged(ctx_max)?,
        };
        held.checked_mul(slots).ok_or_else(past)
    }

    /// What one resident sequence of a load of the file holds on its card
    /// ([`SeqTerms`]): its stores over the file's layers ([`KvLayout`]: each
    /// layer's window ring, compressed rows, index keys and compressor
    /// state), no draft (the DSpark draft's window is its own card's), and
    /// nothing beside them — the body's sequence is its layers' caches alone.
    /// Its ring shadows are host bytes, which [`SeqTerms::slots_of`] counts
    /// on the host ([`crate::placement::KvBytes::shadow_bytes`]).
    #[must_use]
    pub fn seq_terms(&self) -> SeqTerms<'_> {
        SeqTerms {
            layers: Stores {
                kv: &self.kv,
                count: self.model.layers,
            },
            draft: None,
            beside: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use gguf::GgmlType;

    use super::{PASS_ROWS, PlaceError, pass_heads_bytes};
    use crate::placement::ctx_ask::{
        Ask, AskError, Limit, PlanRefusal, Rule, Short, Side, Steps, choose, probe_of,
    };
    use crate::placement::{Card, ModelTensor, ModelTensors, PlacementError, Role};
    use bloomery_levers::KvHost;

    fn card(head: bool) -> Card {
        Card {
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
            layers: 0..1,
            head,
            token_embedding: false,
            reserve_only: false,
            reserves: Vec::new(),
        }
    }

    fn model(head: bool) -> ModelTensors {
        let tensors = head
            .then(|| ModelTensor {
                name: "output.weight".to_string(),
                shard: 0,
                layer: None,
                role: Role::Head,
                ty: GgmlType::Q8_0,
                dims: vec![4096, 129_280],
                file_bytes: 4096 / 32 * 34 * 129_280,
                gathered_rows: None,
            })
            .into_iter()
            .collect();
        ModelTensors {
            tensors,
            layers: 1,
            experts: 0,
            experts_used: 0,
            bf16_words: |_| false,
            dense_slab: None,
        }
    }

    /// The passes' heads a plan adds to the head card's prompt term: a load of two or more
    /// slots runs the pair pass of a row a slot, whose row-2 head of 129,280 rows over 4,096
    /// values under the RMS norm (549,900 B: input and normed rows, logits, readback words) the
    /// card's allocator packs into one shared 2 MiB granule. One slot adds none and another
    /// card none, so a one-slot plan's fronts, and with them its experts and every term, are
    /// the plan's before the heads; a file with no head reads none there, and two slots of it
    /// are refused by name. FAIL-first: the plan counted no row head past the load's own.
    #[test]
    fn two_slots_count_the_pair_passes_row_head() {
        assert_eq!(PASS_ROWS, 2);
        let (with, headless) = (model(true), model(false));
        let (head_card, other) = (card(true), card(false));
        let heads =
            |m: &ModelTensors, c: &Card, slots| pass_heads_bytes(m, c, slots).expect("the heads");
        assert_eq!(heads(&with, &head_card, 2), 2 << 20);
        assert_eq!(heads(&with, &head_card, 4), 2 << 20);
        assert_eq!(heads(&with, &head_card, 1), 0);
        assert_eq!(heads(&with, &other, 2), 0);
        assert_eq!(heads(&headless, &head_card, 1), 0);
        assert!(matches!(
            pass_heads_bytes(&headless, &head_card, 2),
            Err(PlacementError::PassHeads)
        ));
        let row = crate::placement::heads::model_row_heads(
            &with,
            true,
            crate::placement::heads::HeadLayout::PerRow,
            1..=2,
        )
        .expect("a head");
        // PIN(2026-12-23): 549,900 and the one-row argmax's key and ticket, 2·8 B.
        assert_eq!(row.bytes(), 549_916);
    }

    /// A plan refused by the K/V pages past the host's room reads as a short host, so a set
    /// context over it is `DoesNotFit` naming the host and the largest share that holds, and
    /// the default steps down to that share, where the refusal had stopped the load by its own
    /// name. Other refusals keep their error. FAIL-first: `short` with the card's reading alone
    /// leaves the refusal the seat's error at the first ask, for both asks.
    #[test]
    fn kv_pages_past_the_host_room_ask_a_smaller_context() {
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
        assert!(PlaceError::Broken(Vec::new()).short().is_none());
        let AskError::DoesNotFit {
            short,
            largest,
            slots,
            ..
        } = choose(Ask::Set { total: 16 * 1024 }, 1, LIMIT, STEPS, plan_at)
            .err()
            .expect("the set context is over the room")
        else {
            panic!("a set context over the host room is DoesNotFit");
        };
        assert_eq!((short.on, largest, slots), (Side::Host, Some(4096), 1));
        let chosen = choose(Ask::Default, 1, LIMIT, STEPS, plan_at)
            .expect("the default steps down to the pages the host holds");
        assert_eq!(chosen.slot_ctx, 4096);
        assert!(
            matches!(chosen.rule, Rule::Fitted { from, short } if from == 16 * 1024 && short.on == Side::Host),
            "fitted from the target on the host"
        );
        // A refusal that is not short stays the seat's own.
        let broken = choose(Ask::Default, 1, LIMIT, STEPS, |_| {
            probe_of::<u64, _>(Err(PlaceError::Placement(PlacementError::KvHostFloor {
                floor: 7,
            })))
        });
        assert!(matches!(
            broken,
            Err(AskError::Plan(PlaceError::Placement(_)))
        ));
    }

    /// The NVMe tier's floor over the host room, which the slots' shadows and the context's pages
    /// raise, is a short host like the pages' own: a set context over it is `DoesNotFit` naming
    /// the host and the largest share that holds, and the default steps down to that share,
    /// where the floor's refusal ended the load before the slots' share was asked. FAIL-first:
    /// `short` without the floor's reading leaves it the seat's error at the first ask, for both
    /// asks.
    #[test]
    fn the_host_room_floor_asks_a_smaller_context_too() {
        const BASE: u64 = 10_000;
        const PER_POS: u64 = 10;
        const ROOM: u64 = 50_000;
        const SLOTS: usize = 4;
        const STEPS: Steps = Steps {
            floor: 1024,
            step: 1024,
        };
        const LIMIT: Limit = Limit {
            positions: 16 * 1024,
            source: "trained",
        };
        let floor = |c: u64| {
            let floor = BASE + c * PER_POS;
            PlaceError::Placement(PlacementError::HostRoomFloor {
                room: ROOM,
                floor,
                base: BASE,
                layer: 0,
                need: floor,
                arena: None,
            })
        };
        // A slot's context holds while the floor stays in the room: up to 3,072 of the steps.
        let plan_at = |c: u64| {
            probe_of(if BASE + c * PER_POS <= ROOM {
                Ok(c)
            } else {
                Err(floor(c))
            })
        };
        assert_eq!(
            floor(4096).short(),
            Some(Short {
                on: Side::Host,
                need: BASE + 4096 * PER_POS,
                room: ROOM
            })
        );
        assert_eq!(floor(4096).card_short(), None);
        let AskError::DoesNotFit { short, largest, .. } =
            choose(Ask::Set { total: 16 * 1024 }, SLOTS, LIMIT, STEPS, plan_at)
                .err()
                .expect("the slots' total is over the floor")
        else {
            panic!("a set context over the host floor is DoesNotFit");
        };
        assert_eq!((short.on, largest), (Side::Host, Some(3072)));
        let chosen = choose(Ask::Default, SLOTS, LIMIT, STEPS, plan_at)
            .expect("the default steps down to the floor the host holds");
        assert_eq!(chosen.slot_ctx, 3072);
        assert!(
            matches!(chosen.rule, Rule::Fitted { from, short } if from == 16 * 1024 && short.on == Side::Host),
            "fitted from the target on the host"
        );
    }
}
