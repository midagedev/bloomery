//! GPU gate for GLM-5.3-Flash on plan (b′) (`--place bp`): the stage on the
//! largest card in view and the expert tier on the next, against one card
//! holding the same expert sets.
//!
//! Two loads of one plan (b′) at two KDA lanes (`PlanInputs::plan_lanes`,
//! `KdaLanes::Two`: the load the two-row verify runs on), one after the
//! other:
//!
//! 1. the reference: the plan with every tier segment moved onto the stage
//!    card (each routed stack's stage and tier lists joined, the host's
//!    untouched) and the tier card dropped from the plan's machine, opened by
//!    `Body::open_placed_lanes` — the stage card holds the union, and no tier
//!    code runs;
//! 2. the two cards, through the binaries' own open
//!    (`app::arch::glm5next::open_pair`, whose load hangs the plan's tier
//!    card under the host tier).
//!
//! Memory: both plans are made under the card budget [`BUDGET`]
//! (`PlanLevers::card_budget_bytes`; `BLOOMERY_CARD_BUDGET` is refused here,
//! so the environment cannot move the sets). It caps every card, the tier's
//! too. Without it the union is the stage's set plus the tier's, each
//! planned up to its own card's usable bytes, and the two together pass the
//! stage card's. Under it the stage's resident bytes are at most `BUDGET` and
//! the tier's experts at most `BUDGET` less its batch reserve, so the reference
//! holds at most 2 · `BUDGET` = 32 GiB [derived from the placement's rule]. Every load feeds a
//! prompt call as a prompt batch (`PrefillMode::Batch`, set here). Each
//! layer's stage card keeps its id prefix and the tier the next ids, so the
//! preconditions below are met by the prompt's routing, which the run checks.
//!
//! The prompt is the GLM prose of the `d1k` reference set (its prefill ids,
//! through `refset::arch::glm5next`). Each load runs three legs, each from a
//! reset:
//!
//! - step: the first [`PROMPT`] ids one decode step each, then [`STEPS`]
//!   greedy steps, every position's argmax and logits read;
//! - pair: the same [`PROMPT`] decode steps, then [`PASSES`] verifies of two
//!   rows (`GpuModel::step_rows`), the draft of each row 1 the step leg's
//!   next greedy token, made wrong on every third pass; each pass keeps
//!   both rows when row 0 is the draft and its first row otherwise
//!   (`rollback` and `keep_rows(…, PassKind::Pair)`), its rows' tokens, kept
//!   count and both rows' logits read;
//! - call: the first [`CALL_PROMPT`] ids as one prompt call (one batch: the
//!   tier serves the slots of its experts from the batch), its token and
//!   logits row read.
//!
//! The two cards' load then runs a group leg, from a reset each: the first
//! [`GROUP_PROMPT`] ids (two batches) as one prompt call at groups of one
//! batch and at groups of two (`set_prefill_group`), each call's token and
//! logits row read.
//!
//! Clauses, against the reference:
//! - decode bits: the step and pair legs' tokens, kept counts and logits
//!   rows bit for bit the reference's;
//! - call bits: the call leg's token and logits row bit for bit the
//!   reference's (no decode step follows the call, so a decode defect cannot
//!   turn this clause red);
//! - group bits: the group leg's call at groups of two bit for bit its call
//!   at groups of one — a tiered layer's join reads its unit's route weights
//!   and tier places after the next unit's front has routed;
//! - structure: the stage's captured step graph holds the reference's node
//!   count with each load's own fully-carded layers' go/wait omissions added
//!   back (the reference fully cards the tier's layers, each taking the
//!   hostless path, where the stage keeps every tiered layer hybrid);
//! - precondition: every layer the tier holds experts of was sent at least
//!   one routed slot by the decode legs (the step and pair legs together, the
//!   tier's per-layer hits), and by the call alone, whose batch the tier
//!   served (its batch services); the pair passes kept and rejected a draft
//!   each at least once; the tier's layers are the stage's hybrid layers; or
//!   the run proves nothing and fails by name. A miss is a prompt too short
//!   for the routing (raise [`PROMPT`], [`STEPS`] or [`PASSES`]), not a
//!   defect of the tier.
//!
//! `--residency`: the serving placements' residency
//! (`bloomery_levers::GLM_RESIDENCY_UNSET`, `mid-p0-s1`) beside the tier, two
//! loads of plan (b′) through the binaries' opens, one after the other: the
//! plain load (`app::arch::glm5next::open_resident`, one KDA lane), then the
//! NextN load (`open_nextn`, the draft beside the target), each under the
//! word. The residency machine moves the stage card's experts, so a card
//! expert served on the host computes other bits than on the card and no
//! one-card load is a bit reference here; the clauses hold the schedule to
//! itself:
//!
//! - `res-twice` (determinism): a history — a clear (the residency back to
//!   its seed), the first [`PROMPT`] ids as one prompt call, then [`STEPS`]
//!   greedy steps, each step's argmax and logits FNV — run twice gives the
//!   same tokens, logits, boundaries and landings, and flips landed;
//! - `res-mtp-twice`: on the NextN load, the drafted history (the MTP window,
//!   [`DRAFT_STEPS`] ids) twice gives the same ids, windows, boundaries and
//!   landings, flips landed;
//! - `res-tier-fixed` and `res-mtp-tier-fixed` (no tier expert moves): after
//!   the histories, the host slot map's tier entries are the load's, the
//!   tier card's set is the map's tier rows, and the stage card's copy of the
//!   map, read back, is the host map's stage view with every tier expert on
//!   the host mark — no card slot names a tier expert; and the histories sent
//!   every tier layer a routed slot, so the tier served under the machine.
//!
//! `--nextn`: the NextN draft beside the tier at residency `off`, against the
//! one-card NextN load holding the same expert sets:
//!
//! - `nextn-refuse`: a NextN plan of (b′) whose next-token layer's routed
//!   stack puts expert 0 on the tier is refused by name before anything
//!   uploads (`bloomery_gpu_glm5next::NEXTN_ON_TIER`: the walk serves that
//!   layer on the host through the batch port and runs no tier join);
//! - then two loads, one after the other: the reference, the NextN plan's
//!   target plan with its tier segments joined onto the stage card
//!   ([`union_plan`]) and no tier, opened by `Body::open_placed_nextn_with`;
//!   the two cards through `open_nextn`. `nextn-bits`: the drafted history's
//!   ids and windows (each window's proposal and kept rows) on the two cards
//!   are the reference's, a draft kept and one rejected among them;
//! - `nextn-stage` (the draft's walk stays on the stage card): on the two
//!   cards the slot map's row for the next-token layer holds no tier and no
//!   card entry, the windows enqueued no tier batch service (the walks use
//!   the batch port, the verifies the step port), and the windows sent every
//!   tier layer a routed slot.
//!
//! `--records`: the `load` record `generate_glm5next` prints (the binary
//! built beside this one, run as a child: [`RECORD_TOKENS`] prompt ids, `-n
//! 2`) names the cards the model runs on — `cards` the largest card alone
//! under `--place a` with no tier fields, the two largest under `--place bp`
//! with the tier's experts (`tier_experts` > 0) — as a V4.1 binary's load
//! record names them (`generate::with_cards`): the record read by the
//! binary's kinds (`record::Log`, `tools/bloomery/records.py`'s rules), each
//! `cards` item exactly the driver name of the device the placement resolves
//! to; the same check on
//! the line with its first card's name grown by a letter inside the brackets
//! is red. A child run with no `--place` takes the common unset rule
//! (`generate::Place::choose`, by the GLM family's rule): on this gate's two
//! cards its `place unset` record keeps `bp`, the offer's tier at or past the
//! rule's break-even, naming the tier's experts in the plan at the child's
//! default context — held to this gate's own plan of the same question
//! ([`tier_experts_here`]), the census the only difference — and the rule's
//! break-even and basis. Three loads, one a
//! process.
//!
//! `--node`: the plan's one expert tier on a node (`BLOOMERY_TIER_NODES`, a loopback node
//! of this binary's own with no model file, `--node-serve`, so a fed open over
//! `BLOOMERY_TIER_LINK=tcp`), the
//! prompt batch served. A tier on a node has no block leg (`LegTier` reads no block
//! planes), so the batch's host serves the node's experts and every tier layer is
//! `Slot::Host` in the batch's view (`HostTier::batch_slots`); a body that routes the
//! batch by the step's map is refused there by name. The load is a second run of this
//! binary (`--node0`: the node lever is read at every load) on one card in view: the
//! node's card is the stage's own, so the plan's card budget splits the device
//! (`node_machine`, which `Place::machine` refuses on one device); on two cards in view
//! the node is pinned to the tier card (`node_device`), which its census then lists
//! alone. Three clauses, each a
//! self-consistency clause that both tiers run (the real tier needs two cards in view,
//! else it is left by name):
//! - `node_load`: the node printed its `fed open` line, and the load's tier holds
//!   experts on at least one layer, opened on the node's card;
//! - `node_batch`: the call of [`CALL_PROMPT`] ids as one prompt batch over the node
//!   tier is served, then [`NODE_STEPS`] greedy decode steps over it, every token inside
//!   the vocabulary and every logits row finite. A refusal of the batch is the clause's
//!   red, its text printed;
//! - `node_call_bits`: that call's token and logits row are, bit for bit, those of the
//!   same call on this process's load of the stage card with no tier
//!   (`node_reference`, read before the node starts): the batch's host serves a node's
//!   experts as it serves the host tier's, and the stage card keeps the same experts
//!   under the same budget. FAIL-first: the host's sum of one node-homed layer skipped
//!   in the batch moves the row.
//!
//! Cards: every arm asks the view for what it needs before any load. Plan (b′)
//! takes two cards in view (the stage the largest, the tier the next); the bits
//! and `--nextn` arms' reference holds the stage's experts and the tier's on
//! the stage card alone, which takes the plan's own values
//! ([`tier::union_lack_of`]) in usable bytes. A view without them leaves the
//! arm's clauses by name (`tier::defer_for_room`, `no-card-room`), in either
//! tier, and loads nothing: `--records` still runs its `--place a` child on
//! one card.
//!
//! Tiers (`BLOOMERY_TIER`): the card budget is [`BUDGET`] in the real tier and the header's in the fixture tier
//! (`shared/glm5next_tier.rs`). The clauses that need the file's trained weights (a pair that accepts a proposal, flips
//! landed and an expert admitted, the plan with no budget leaving tier experts, the unset rule's bp at the real file's
//! tier size) are `Tag::FileBound` and the fixture tier defers them to the real tier by name; every bit-for-bit clause
//! runs on the fixture.

#[cfg(feature = "glm5next")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_glm5next_twocard", gate::run())
}

#[cfg(feature = "glm5next")]
#[path = "shared/glm5next_tier.rs"]
mod glm5next_tier;

#[cfg(feature = "glm5next")]
#[allow(
    dead_code,
    reason = "shared with generate_glm5next and bloomery-serve; this gate calls tier_batch"
)]
#[path = "shared/glm5next_place.rs"]
mod glm_place;

#[cfg(feature = "glm5next")]
#[allow(
    dead_code,
    reason = "the gates that start a node share the module; each takes the helpers it reads"
)]
#[path = "shared/node_proc.rs"]
mod node_proc;

#[cfg(feature = "glm5next")]
#[path = "shared/quiet.rs"]
mod quiet;

#[cfg(feature = "glm5next")]
#[allow(
    dead_code,
    reason = "the two-card gates share the module; each takes the helpers it reads"
)]
#[path = "shared/tier_twocard.rs"]
mod tier_twocard;

#[cfg(feature = "glm5next")]
mod gate {
    use std::io::Write;
    use std::net::{SocketAddr, TcpListener};
    use std::process::Command;
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::{Duration, Instant};

    use app::arch::glm5next::{GlmCfg, open_nextn, open_pair, open_resident};
    use app::mtp::{MtpDraft, open_draft};
    use app::{Loaded, OpenArgs, Session};
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::slots::Slot;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::host::tier::TierSet;
    use bloomery_gpu::hybrid::HOST;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::generate::Place;
    use bloomery_gpu_gates::record::{self, Fields, ReadError};
    use bloomery_gpu_gates::residency38::{
        CHECKPOINTS_RESERVE, Seqs, checkpoints_pinned, glm_machine,
    };
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{Fnv1a64, GateError, checks_failed, fnv_row, verdict};
    use bloomery_gpu_glm5next::{
        Body, Glm5nextModel, NEXTN_ON_TIER, PrefillMode, TIER_BEFORE_UPLOAD, checkpoint_price,
        feed, set_prefill_group,
    };
    use bloomery_levers::{
        CARD_BUDGET, CARD_DONTNEED, GLM_RESIDENCY_UNSET, HOST_LOCK, HOST_POPULATE, TIER_LINK,
        TIER_NODES,
    };
    use model::arch::glm5next::names;
    use model::arch::glm5next::place::{self, KdaLanes, NextnInputs, NextnPlan, PlanInputs};
    use model::placement::workstation::{self, CardSpec, TierBatchBytes};
    use model::placement::{
        self, Device, ExpertList, Format, Machine, Plan, PlanLevers, Role, Row, Segment,
    };
    use runtime::swaprule::KeptRows;
    use runtime::{Advance as _, Committed, Out, PassSink, Stop, Target, Want};

    use crate::glm5next_tier;
    use crate::node_proc::{LISTENING, Proc, on_device, tier_server};
    use crate::quiet::Quiet;
    use crate::tier_twocard::{self, Leg, Sent, plus, same, sent_between, sent_every};
    use model::placement::union_plan;

    const NAME: &str = "gate_glm5next_twocard";
    /// The card budget both plans are made under (module header: the union
    /// it leaves is the stage card's to hold).
    const BUDGET: u64 = 16 << 30;
    /// The clauses of each arm, each declared where it runs and left by name where the cards in view lack what the arm
    /// needs.
    const PRECONDITION_SETS: &str =
        "precondition sets: the tier holds experts on the stage's hybrid layers";
    const DECODE_STEP: &str = "decode bits: step";
    const DECODE_PAIR: &str = "decode bits: pair";
    const CALL_BITS: &str = "call bits";
    const GROUP_BITS: &str = "group bits: groups of two against groups of one";
    const STRUCTURE: &str = "structure: the stage's step graph has the reference's node count";
    const PRECONDITION_PAIR: &str = "precondition pair: a pass keeps its draft";
    const PRECONDITION_SENT: &str = "precondition sent: every tier layer was sent a routed slot";
    const BITS_CLAUSES: [&str; 8] = [
        PRECONDITION_SETS,
        DECODE_STEP,
        DECODE_PAIR,
        CALL_BITS,
        GROUP_BITS,
        STRUCTURE,
        PRECONDITION_PAIR,
        PRECONDITION_SENT,
    ];
    const RES_TWICE: &str = "res-twice: the same history twice";
    const RES_TIER_FIXED: &str = "res-tier-fixed";
    const RES_MTP_TWICE: &str = "res-mtp-twice: the same drafted history twice";
    const RES_MTP_TIER_FIXED: &str = "res-mtp-tier-fixed";
    const RESIDENCY_CLAUSES: [&str; 4] =
        [RES_TWICE, RES_TIER_FIXED, RES_MTP_TWICE, RES_MTP_TIER_FIXED];
    const NEXTN_REFUSE: &str = "nextn-refuse";
    const NEXTN_BITS_KEPT: &str = "nextn-bits: a draft is kept";
    const NEXTN_BITS: &str =
        "nextn-bits: the drafted history's ids and windows are the reference's";
    const NEXTN_STAGE: &str = "nextn-stage";
    const RECORDS: &str = "records";
    const RECORDS_BP: &str = "records (--place bp)";
    const RECORDS_UNSET: &str =
        "records-unset: the unset rule keeps bp at the real file's tier size";
    const NODE_LOAD: &str = "node_load";
    const NODE_BATCH: &str = "node_batch";
    const NODE_CALL: &str = "node_call_bits";
    const NODE_CLAUSES: [&str; 3] = [NODE_LOAD, NODE_BATCH, NODE_CALL];
    /// The node arm's two runs of this binary: the parent (`--node`) and the load whose
    /// tier is on the node (`--node0`), which tells the parent its results as `NODEARM
    /// result <clause> <verdict>` lines.
    const NODE: &str = "--node";
    const NODE0: &str = "--node0";
    /// The node itself, a third run of this binary: the `tier_server` bin serves GLM's tier only
    /// when built with `glm5next`, which the one feature set every recipe builds it with leaves out.
    const NODE_SERVE: &str = "--node-serve";
    const RESULT: &str = "NODEARM result";
    /// The node run's call leg, `NODEARM call <token> <fnv1a64 of the logits row, hex>`.
    const CALL: &str = "NODEARM call";
    /// Greedy decode steps after the node run's prompt batch.
    const NODE_STEPS: usize = 4;
    /// The node run's bound: a load of the plan with a fed tier, one batch and the steps.
    const NODE_RUN_BOUND: Duration = Duration::from_secs(1800);
    /// How long the parent waits for a line, or an exit, a finished run left.
    const LINE_WITHIN: Duration = Duration::from_secs(10);
    /// Cache rows: every position the latent layers attend whole
    /// (`place::dense_positions`), past every leg's last position.
    const CTX: usize = 2051;
    /// Prompt positions of the step and pair legs, one decode step each.
    const PROMPT: usize = 32;
    /// Greedy steps after the step leg's prompt: past the pair leg's last
    /// draft (two tokens a pass at most, and the next).
    const STEPS: usize = 48;
    /// Verifies of two rows after the pair leg's prompt.
    const PASSES: usize = 16;
    /// Prompt positions of the call leg's prompt call, one whole batch
    /// (`prefill::T_MAX`): with each layer's tier on the ids after its stage
    /// prefix, the call's routing must reach every tier layer.
    const CALL_PROMPT: usize = 512;
    /// Prompt positions of the group leg's calls: two whole batches, one
    /// group at groups of two.
    const GROUP_PROMPT: usize = 1024;
    /// The vocabulary: a wrong draft is the right one plus one, within it.
    const N_VOCAB: u32 = 154_880;
    /// Ids the drafted histories generate after their prompt call.
    const DRAFT_STEPS: usize = 48;
    /// The rows a drafted window verifies: the target's next token and one
    /// proposal.
    const PAIR: usize = 2;
    /// A refusal before the upload reads the files' headers and the plan only.
    const REFUSE_BOUND_S: f64 = 120.0;
    /// Prompt ids the `--records` arm's child runs.
    const RECORD_TOKENS: usize = 8;
    /// The GLM family's unset rule as the child names it
    /// (`shared/glm5next_place.rs`'s `TIER_RULE`): the tier experts that keep
    /// the offer's tier card, and the card file that decides them.
    const BREAK_EVEN: u64 = 526;
    const TIER_BASIS: &str = "docs/cards/glmbp-ab.card";
    /// How far the child's `place unset` tier count may sit from this gate's
    /// own plan of the same question ([`tier_experts_here`]): two census
    /// readings of the same locked card seconds apart, in experts the plan
    /// spread within.
    // PIN(2026-11-12): ±13 experts, the half-width the literal band carried
    // (1503..=1529, about 15,331,000 B an expert) before the count moved to
    // the gate's own plan as its centre: the prompt reserve the plan now
    // counts on every card — the tier's too — grew to the whole first prompt
    // pass and the child's 1480 fell out of the band. The drift itself covers
    // far less (two readings of the same idle card), and the centre moves
    // with the code, so the width stays the conservative bound it was.
    const TIER_DRIFT: u64 = 13;

    /// The prompt: the `d1k` set's prefill ids.
    fn prompt() -> Result<Vec<u32>, GateError> {
        let prefill = glm5next_tier::d1k_prefill()?;
        let n = PROMPT.max(CALL_PROMPT).max(GROUP_PROMPT);
        if prefill.len() < n {
            return Err(format!(
                "the d1k set's prefill is {} ids, the gate reads {n}",
                prefill.len()
            )
            .into());
        }
        Ok(prefill[..n].to_vec())
    }

    /// The tiered load through the binaries' open, refused unless its tier's
    /// `Gpu` is the plan's tier card.
    fn open_two(
        machine: impl Fn(usize) -> Machine,
        cfg: &GlmCfg,
        at: TierAt,
    ) -> Result<Session<Body>, GateError> {
        let t0 = Instant::now();
        let file = glm5next_tier::open()?;
        let args = OpenArgs {
            place: Place::Bp.name(),
            machine,
            ctx: CTX,
            mode: StepMode::Graph,
            cfg: cfg.clone(),
        };
        let s = open_pair(file, args, &mut Quiet)?.ok_or("the open planned nothing")?;
        match at {
            TierAt::Card => tier_on_card(&s, "load", t0)?,
            TierAt::Node => tier_on_node(&s, "node load", t0)?,
        }
        Ok(s)
    }

    /// Where an open's tier is: a card of this process, or a node's.
    #[derive(Clone, Copy)]
    enum TierAt {
        Card,
        Node,
    }

    /// Refused unless `s`'s tier `Gpu` is the plan's tier card; prints the load
    /// line, `what` its name.
    fn tier_on_card(s: &Session<Body>, what: &str, t0: Instant) -> Result<(), GateError> {
        let m = s.model();
        let stage = (m.gpu().device_name()?, m.resident_bytes());
        tier_twocard::tier_on_card(what, t0, (&stage.0, stage.1), m.body(NAME)?.hybrid())
    }

    /// Refused unless `s`'s tier is on a node's card; prints the load line,
    /// `what` its name.
    fn tier_on_node(s: &Session<Body>, what: &str, t0: Instant) -> Result<(), GateError> {
        let m = s.model();
        let stage = (m.gpu().device_name()?, m.resident_bytes());
        tier_twocard::tier_on_node(what, t0, (&stage.0, stage.1), m.body(NAME)?.hybrid())
    }

    /// A reference: `plan` opened on card 0 with no tier, the stage card holding `holds`
    /// (the union of [`union_plan`], or the stage's experts with the host serving the rest).
    fn open_union(
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        cfg: &GlmCfg,
        holds: &str,
    ) -> Result<Session<Body>, GateError> {
        let t0 = Instant::now();
        let file = glm5next_tier::open()?;
        let mut model = Body::open_placed_lanes(
            file,
            plan,
            inputs,
            0,
            cfg.host,
            Residency::Off,
            KdaLanes::Two,
        )?;
        model.set_mode(StepMode::Graph);
        if !model.body(NAME)?.hybrid().tiers().is_empty() {
            return Err("the reference load holds a tier card".into());
        }
        tier::opened_on_rank("reference", model.gpu(), 0)?;
        let s = Loaded::from_model(model, cfg.clone(), u32::try_from(plan.ctx_max)?)
            .ready(&mut Quiet)?;
        println!(
            "reference load in {:.1} s: {} ({} B) holds {holds}, no tier",
            t0.elapsed().as_secs_f64(),
            s.model().gpu().device_name()?,
            s.model().resident_bytes(),
        );
        Ok(s)
    }

    /// What a load's three legs read, and what they sent the tier.
    struct Run {
        step: Leg,
        pair: Leg,
        call: Leg,
        stage_nodes: usize,
        /// Pair passes that kept their draft, and that rejected it.
        accepts: usize,
        rejects: usize,
        /// What the decode legs together and the call alone sent the tier;
        /// `None` without one.
        sent_decode: Option<Sent>,
        sent_call: Option<Sent>,
    }

    /// The tier's per-layer hits and batch counters since load; `None`
    /// without a tier.
    fn tier_counts(m: &Glm5nextModel) -> Result<Option<Sent>, GateError> {
        Ok(tier_twocard::tier_counts(m.body(NAME)?.hybrid()))
    }

    /// One decode step of `id`, its token and logits into `leg`.
    fn step(m: &mut Glm5nextModel, id: u32, leg: &mut Leg) -> Result<u32, GateError> {
        let tok = m.step(&[id])?;
        leg.tokens.push(tok);
        leg.logits.push(m.logits()?);
        Ok(tok)
    }

    /// The three legs (module header).
    fn legs(s: &mut Session<Body>, prompt: &[u32]) -> Result<Run, GateError> {
        let m = s.model_mut();
        let mut leg = Leg::default();
        m.reset()?;
        let before = tier_counts(m)?;
        let mut tok = 0;
        for &id in &prompt[..PROMPT] {
            tok = step(m, id, &mut leg)?;
        }
        let stage_nodes = m.step_graph_nodes()?.len();
        // The greedy run from the prompt's last token: g[0] the prompt's
        // argmax, g[i + 1] the argmax after g[i].
        let mut greedy = vec![tok];
        for _ in 0..STEPS {
            tok = step(m, tok, &mut leg)?;
            greedy.push(tok);
        }
        let sent_step = sent_between(before, tier_counts(m)?);
        let step_leg = leg;

        let mut leg = Leg::default();
        let (mut accepts, mut rejects) = (0, 0);
        m.reset()?;
        for &id in &prompt[..PROMPT] {
            m.step(&[id])?;
        }
        let before = tier_counts(m)?;
        let mut k = 0;
        for pass in 0..PASSES {
            let (last, next) = (greedy[k], greedy[k + 1]);
            let draft = if pass % 3 == 2 {
                (next + 1) % N_VOCAB
            } else {
                next
            };
            let at = m.pos();
            let rows = m.step_rows::<2>([last, draft])?;
            let [a, b] = m.rows_logits::<2>()?;
            let kept = if rows[0] == draft { 2 } else { 1 };
            m.rollback(at + u32::try_from(kept)?)?;
            m.keep_rows(KeptRows::prefix(kept), PassKind::Pair)?;
            leg.tokens.extend_from_slice(&rows[..kept]);
            leg.logits.push(a);
            leg.logits.push(b);
            leg.kept.push(kept);
            if kept == 2 {
                accepts += 1;
            } else {
                rejects += 1;
            }
            k += kept;
            if k + 1 >= greedy.len() {
                return Err(format!(
                    "pass {pass} reached greedy token {k} of {}; the step leg runs too few steps",
                    greedy.len()
                )
                .into());
            }
        }
        let sent_pair = sent_between(before, tier_counts(m)?);
        let pair_leg = leg;

        let mut leg = Leg::default();
        m.reset()?;
        let before = tier_counts(m)?;
        let tok = feed(m, &prompt[..CALL_PROMPT])?;
        let sent_call = sent_between(before, tier_counts(m)?);
        leg.tokens.push(tok);
        leg.logits.push(m.logits()?);
        Ok(Run {
            step: step_leg,
            pair: pair_leg,
            call: leg,
            stage_nodes,
            accepts,
            rejects,
            sent_decode: plus(sent_step, sent_pair),
            sent_call,
        })
    }

    /// The group leg on `s`: the first [`GROUP_PROMPT`] ids of `prompt` as one
    /// call at groups of one batch, then at groups of two, each from a
    /// reset, its token and logits row; the session left at groups of one.
    fn group_leg(s: &mut Session<Body>, prompt: &[u32]) -> Result<[Leg; 2], GateError> {
        let m = s.model_mut();
        let mut out = [Leg::default(), Leg::default()];
        for (leg, g) in out.iter_mut().zip([1, 2]) {
            set_prefill_group(m, g)?;
            m.reset()?;
            let tok = feed(m, &prompt[..GROUP_PROMPT])?;
            leg.tokens.push(tok);
            leg.logits.push(m.logits()?);
        }
        set_prefill_group(m, 1)?;
        m.reset()?;
        Ok(out)
    }

    /// Which of the gate's runs the command line asks for (module header).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Arm {
        /// No flag: the tier against the union, residency off, no draft.
        Bits,
        /// `--residency`.
        Residency,
        /// `--nextn`.
        Nextn,
        /// `--records`.
        Records,
        /// `--node`.
        Node,
        /// `--node0`: the node arm's load, a run of its parent's.
        Node0,
        /// `--node-serve`: the node arm's node, a run of its parent's.
        NodeServe,
    }

    /// The arm the command line names; any other argument is refused by name.
    fn arm_of() -> Result<Arm, GateError> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            [] => Ok(Arm::Bits),
            ["--residency"] => Ok(Arm::Residency),
            ["--nextn"] => Ok(Arm::Nextn),
            ["--records"] => Ok(Arm::Records),
            [NODE] => Ok(Arm::Node),
            [NODE0] => Ok(Arm::Node0),
            [NODE_SERVE] => Ok(Arm::NodeServe),
            _ => Err(format!(
                "{NAME} takes no flag, --residency, --nextn, --records or --node (the module \
                 header; --node0 is the node arm's own run), not {args:?}"
            )
            .into()),
        }
    }

    pub fn run() -> Result<(), GateError> {
        let arm = arm_of()?;
        let levers =
            bloomery_levers::at_main(&tier::acts_on(&[HOST_POPULATE, HOST_LOCK, CARD_DONTNEED])?)?;
        if arm == Arm::NodeServe {
            return node_serve();
        }
        glm5next_tier::init_file()?;
        // Both plans run under one budget that no environment moves: the real tier's
        // [`BUDGET`], a parameter of the real file (the union it leaves is the stage card's to hold); the
        // fixture tier's, the header's, which the generator planned to put half of the experts
        // on a card.
        let place_levers = match Tier::from_env()? {
            Tier::Real => PlanLevers {
                card_budget_bytes: Some(BUDGET).into(),
                ..PlanLevers::default()
            },
            Tier::Fixture => glm5next_tier::plan_levers(&levers, 0)?,
        };
        let cfg = GlmCfg {
            place: place_levers,
            host: levers.host(),
            prefill: PrefillMode::Batch,
            group: 1,
        };
        let inputs = PlanInputs::read(&glm5next_tier::open()?)?;
        let pass = match arm {
            Arm::Bits => bits(&cfg, &inputs)?,
            Arm::Residency => residency_arm(&cfg, &inputs)?,
            Arm::Nextn => nextn_arm(&cfg, &inputs)?,
            Arm::Records => records_arm(&levers)?,
            Arm::Node => node_arm(&cfg, &inputs)?,
            Arm::Node0 => return node_run(&cfg, &inputs),
            Arm::NodeServe => unreachable!("--node-serve returned before the file opened"),
        };
        println!("{NAME}: {}", tier::tally_line());
        if !pass {
            return Err(checks_failed());
        }
        if tier::ran_any() {
            println!("PASSED: {NAME}");
        }
        Ok(())
    }

    /// Plan (b′)'s machine for the one sequence every arm loads, its
    /// checkpoints reserved at [`CTX`] positions, on the two largest cards in
    /// view.
    fn bp_machine(inputs: &PlanInputs) -> Result<impl Fn(usize) -> Machine + Copy, GateError> {
        glm_machine(
            Place::Bp.on_host()?,
            Some(place::tier_batch(inputs)?),
            1,
            checkpoint_price(inputs)?,
            u64::try_from(CTX)?,
        )
    }

    /// The bits arm (no flag): the union reference, then the two cards.
    fn bits(cfg: &GlmCfg, inputs: &PlanInputs) -> Result<bool, GateError> {
        if let Some(why) = tier::two_cards_lack()? {
            tier::defer_for_room(&BITS_CLAUSES, &why)?;
            return Ok(true);
        }
        let cfg = cfg.clone();
        let bp = bp_machine(inputs)?;
        let layers = inputs.model.layers;
        let two = bp(layers);
        let plan = inputs.plan_lanes(&two, u64::try_from(CTX)?, &cfg.place, KdaLanes::Two)?;
        let budget = cfg
            .place
            .card_budget_bytes
            .every()
            .ok_or("the gate plans under a card budget")?;
        let tier_n = plan.tier_n_l.first().ok_or("plan (b′) has no tier")?;
        let tier_layers: Vec<usize> = (0..layers)
            .filter(|&l| tier_n.get(l).is_some_and(|&n| n > 0))
            .collect();
        let held = |v: &[u64]| {
            let h: Vec<u64> = v.iter().copied().filter(|&n| n > 0).collect();
            (
                h.iter().min().copied().unwrap_or(0),
                h.iter().max().copied().unwrap_or(0),
            )
        };
        println!(
            "plan (b′) under a card budget of {budget} B: stage {} experts (n_l {:?}), tier {} \
             experts (per layer {:?}) on {} layers, host {} experts",
            plan.cards[0].experts,
            held(&plan.n_l),
            plan.cards.get(1).map_or(0, |c| c.experts),
            held(tier_n),
            tier_layers.len(),
            plan.host.experts
        );
        // The card's whole room holds every routed expert of a file this small, which leaves the
        // tier idle and the plan refused by name; only the real file's host set needs a tier there.
        if tier::run_clause(
            "the plan with no card budget leaves the tier experts",
            Tag::FileBound,
        )? {
            let free = PlanLevers::default();
            let unbudgeted = inputs.plan_lanes(&two, u64::try_from(CTX)?, &free, KdaLanes::One)?;
            println!(
                "plan (b′) with no card budget at ctx {} and one KDA lane (not loaded): stage {} \
                 experts, tier {} experts, host {} experts; per layer stage {:?}, tier {:?}",
                CTX,
                unbudgeted.cards[0].experts,
                unbudgeted.cards.get(1).map_or(0, |c| c.experts),
                unbudgeted.host.experts,
                unbudgeted.n_l,
                unbudgeted.tier_n_l.first()
            );
        }
        // The reference holds the union on the stage card alone: a card without those bytes leaves the
        // arm by name before [`union_plan`] refuses it.
        if let Some(why) = tier::union_lack_of(&plan) {
            tier::defer_for_room(&BITS_CLAUSES, &why)?;
            return Ok(true);
        }
        let hybrid: Vec<usize> = (0..layers)
            .filter(|&l| plan.n_l.get(l).is_some_and(|&n| n > 0))
            .collect();
        let mut pass = true;
        tier::sc(PRECONDITION_SETS)?;
        if hybrid == tier_layers {
            println!(
                "ok precondition sets: the tier holds experts on the stage's {} hybrid layers",
                hybrid.len()
            );
        } else {
            println!(
                "FAIL precondition sets: the tier holds experts on layers {tier_layers:?}, the \
                 stage's hybrid layers are {hybrid:?}"
            );
            pass = false;
        }
        let prompt = prompt()?;

        let flat = Machine {
            tiers: Vec::new(),
            ..two.clone()
        };
        let uplan = union_plan(&plan, &flat)?;
        println!(
            "reference: the stage card holds {} experts, the union of the stage's and the tier's",
            uplan.n_l.iter().sum::<u64>()
        );
        let want = {
            let mut s = open_union(&uplan, inputs, &cfg, "the union")?;
            legs(&mut s, &prompt)?
        };
        let (got, [g1, g2]) = {
            let mut s = open_two(bp, &cfg, TierAt::Card)?;
            let run = legs(&mut s, &prompt)?;
            (run, group_leg(&mut s, &prompt)?)
        };
        for name in [DECODE_STEP, DECODE_PAIR, CALL_BITS, GROUP_BITS, STRUCTURE] {
            tier::sc(name)?;
        }
        pass &= same(DECODE_STEP, &want.step, &got.step);
        pass &= same(DECODE_PAIR, &want.pair, &got.pair);
        pass &= same(CALL_BITS, &want.call, &got.call);
        pass &= same(GROUP_BITS, &g1, &g2);
        // PIN(2026-10-23): the counts compare with each load's own
        // fully-carded layers' go/wait omissions added back (two nodes a
        // layer, the hostless path the engine's step takes): the union
        // fully cards the tier's layers, the stage keeps every tiered layer
        // hybrid, so the raw counts differ by two nodes a tiered layer
        // (measured: 178 against 170 at four tiered layers).
        // PIN(2026-11-01): and one node a tiered layer more on the stage: the
        // union's card layer joins its card sum with the shared expert in one
        // launch (`card_sum_join`), the stage's tier layer keeps the tier's
        // sum and its add in the back.
        let experts = plan.model.experts;
        let omitted = |n_l: &[u64]| 2 * n_l.iter().filter(|&&n| n == experts).count();
        let stage = got.stage_nodes + omitted(&plan.n_l);
        let union = want.stage_nodes + omitted(&uplan.n_l) + tier_layers.len();
        let structure = stage == union;
        println!(
            "{} structure: stage graph of {} nodes beside the reference's {} (go/wait omissions \
             added back: the stage's {}, the reference's {}; the stage's tier layers' separate \
             sum and add: {})",
            if structure { "ok" } else { "FAIL" },
            got.stage_nodes,
            want.stage_nodes,
            omitted(&plan.n_l),
            omitted(&uplan.n_l),
            tier_layers.len()
        );
        pass &= structure;
        // A pass that keeps its draft is the file's NextN layer: a fixture's is random, whose
        // proposals the target refuses, so only the real tier requires one kept.
        let accepts = tier::premise(PRECONDITION_PAIR, Tag::FileBound, got.accepts > 0)?;
        if accepts && got.rejects > 0 {
            println!(
                "ok precondition pair: the passes kept {} drafts and rejected {}",
                got.accepts, got.rejects
            );
        } else {
            println!(
                "FAIL precondition pair: the passes kept {} drafts and rejected {}: the pair clause \
                 needs both",
                got.accepts, got.rejects
            );
            pass = false;
        }
        tier::sc(PRECONDITION_SENT)?;
        pass &= sent_every("decode", got.sent_decode.as_ref(), &tier_layers, false);
        pass &= sent_every("call", got.sent_call.as_ref(), &tier_layers, true);
        Ok(pass)
    }

    // ------------------------------------------ residency beside the tier

    /// A self-consistency clause's verdict, registered as one ([`reported`]).
    fn held(clause: &str, r: Result<bool, GateError>) -> bool {
        reported(clause, tier::sc(clause).and(r))
    }

    /// A clause's verdict, an error it met printed as its red line.
    fn reported(clause: &str, r: Result<bool, GateError>) -> bool {
        r.unwrap_or_else(|e| {
            println!("FAIL {clause}: error \"{e}\"");
            false
        })
    }

    /// What a history saw (module header): the prompt's argmax, each step's
    /// argmax and logits FNV, each boundary's ended pass and the flips that
    /// landed there.
    #[derive(PartialEq)]
    struct History {
        first: u32,
        tokens: Vec<u32>,
        fnvs: Vec<u64>,
        passes: Vec<(PassKind, usize)>,
        landings: Vec<usize>,
    }

    /// The history from a clear (the residency back to its seed), with what
    /// it sent the tier.
    fn history(s: &mut Session<Body>, ids: &[u32]) -> Result<(History, Option<Sent>), GateError> {
        s.clear()?;
        s.model_mut().body_parts(NAME)?.2.take_residency_passes();
        let before = tier_counts(s.model())?;
        let mut next = s.prompt(ids, Want::Argmax)?.argmax();
        let first = next;
        let (mut tokens, mut fnvs) = (Vec::with_capacity(STEPS), Vec::with_capacity(STEPS));
        for _ in 0..STEPS {
            let out = s.step(next, Want::Logits)?;
            if let Out::Logits { row, .. } = out {
                fnvs.push(Fnv1a64::default().f32s(row).value());
            }
            next = out.argmax();
            tokens.push(next);
        }
        let sent = sent_between(before, tier_counts(s.model())?);
        let passes = s.model_mut().body_parts(NAME)?.2.take_residency_passes();
        let h = History {
            first,
            tokens,
            fnvs,
            passes: passes.iter().map(|&(k, r)| (k, r.kept)).collect(),
            landings: passes.iter().map(|(_, r)| r.landed).collect(),
        };
        println!(
            "history: prompt + {STEPS} steps, {} boundaries, {} flips landed",
            h.passes.len(),
            h.landings.iter().sum::<usize>()
        );
        Ok((h, sent))
    }

    /// The windows' proposals and kept rows, as the generation reports them.
    #[derive(Default)]
    struct Windows(Vec<(bool, usize)>);

    impl PassSink<Session<Body>> for Windows {
        type Error = GateError;

        fn begin(&mut self, _: &Session<Body>) -> Result<(), GateError> {
            Ok(())
        }

        fn pass(
            &mut self,
            _: &Session<Body>,
            c: &Committed,
            _: &[u32],
            _: std::time::Duration,
        ) -> Result<(), GateError> {
            self.0.push((c.proposed, c.kept));
            Ok(())
        }
    }

    /// What a drafted history saw: the generated ids, each window's proposal
    /// and kept rows, each boundary's ended pass and the flips that landed.
    #[derive(PartialEq)]
    struct Drafted {
        tokens: Vec<u32>,
        windows: Vec<(bool, usize)>,
        passes: Vec<(PassKind, usize)>,
        landings: Vec<usize>,
    }

    /// The drafted history from a clear: the prompt call with the draft's
    /// store walks, then MTP windows (`Speculative<MtpDraft<Body>, 2>`) for
    /// [`DRAFT_STEPS`] ids; with what the windows alone sent the tier.
    fn drafted(s: &mut Session<Body>, ids: &[u32]) -> Result<(Drafted, Option<Sent>), GateError> {
        s.clear()?;
        s.model_mut().body_parts(NAME)?.2.take_residency_passes();
        let draft = open_draft(s.model(), PrefillMode::Batch, StepMode::Eager)?;
        let mut spec = s.with_draft::<MtpDraft<Body>, PAIR>(draft, &mut Quiet)?;
        let first = spec.prompt(s, ids)?;
        let before = tier_counts(s.model())?;
        let mut w = Windows::default();
        let stop = Stop::new(DRAFT_STEPS, s.ctx())?;
        let out = runtime::generate(s, &mut spec, ids, first, &stop, &mut w)?;
        let sent = sent_between(before, tier_counts(s.model())?);
        let passes = s.model_mut().body_parts(NAME)?.2.take_residency_passes();
        let d = Drafted {
            tokens: out.tokens,
            windows: w.0,
            passes: passes.iter().map(|&(k, r)| (k, r.kept)).collect(),
            landings: passes.iter().map(|(_, r)| r.landed).collect(),
        };
        println!(
            "drafted history: prompt + {} ids in {} windows, {} boundaries, {} flips landed",
            d.tokens.len(),
            d.windows.len(),
            d.passes.len(),
            d.landings.iter().sum::<usize>()
        );
        Ok((d, sent))
    }

    /// Every tier entry of the load's host slot map, `(layer, id, slot)`,
    /// and the tier card's set.
    struct TierHeld {
        entries: Vec<(usize, u32, Slot)>,
        set: TierSet,
    }

    fn tier_held(s: &Session<Body>) -> Result<TierHeld, GateError> {
        let hybrid = s.model().body(NAME)?.hybrid();
        let map = hybrid.slots();
        let mut entries = Vec::new();
        for l in map.layers() {
            for id in 0..u32::try_from(map.n_expert())? {
                if let Some(slot @ Slot::Tier { .. }) = map.slot(l, id) {
                    entries.push((l, id, slot));
                }
            }
        }
        let set = hybrid
            .tiers()
            .first()
            .ok_or("the (b′) load holds no tier card")?
            .set()
            .clone();
        Ok(TierHeld { entries, set })
    }

    /// The layers the loaded map sends tier experts to.
    fn tier_layers_of(s: &Session<Body>) -> Result<Vec<usize>, GateError> {
        let map = s.model().body(NAME)?.hybrid().slots();
        let mut out = Vec::new();
        for l in map.layers() {
            if map.on_tier(l)? > 0 {
                out.push(l);
            }
        }
        Ok(out)
    }

    /// `what` (the tier-fixed clause, module header): `s`'s tier entries are
    /// `load`'s, the tier card's set is the host map's tier rows, and the
    /// stage card's copy of the map, read back, is the host map's stage view
    /// with every tier expert on the host mark.
    fn tier_fixed(what: &str, s: &Session<Body>, load: &TierHeld) -> Result<bool, GateError> {
        let now = tier_held(s)?;
        let m = s.model();
        let body = m.body(NAME)?;
        let map = body.hybrid().slots();
        let same_entries = now.entries == load.entries;
        let set_is_map = now.set == load.set && TierSet::of_map(map, 0)? == load.set;
        m.gpu().stream().synchronize()?;
        let copy = body.slot_copy().buf().to_host_vec(m.gpu().stream())?;
        let view_ok = copy == map.stage_view();
        let mut named = Vec::new();
        for &(l, id, _) in &load.entries {
            let at = map
                .row_offset(l)
                .ok_or_else(|| format!("no row offset for layer {l}"))?
                + usize::try_from(id)?;
            if copy.get(at) != Some(&HOST) {
                named.push((l, id, copy.get(at).copied()));
            }
        }
        let moved = load
            .entries
            .iter()
            .filter(|e| !now.entries.contains(e))
            .count();
        let ok =
            !load.entries.is_empty() && same_entries && set_is_map && view_ok && named.is_empty();
        println!(
            "{what}: {} tier entries at load, {moved} of them moved, {} now; the tier's set the \
             map's tier rows {set_is_map}; the stage card's copy the host map's stage view \
             {view_ok}, tier experts at a card slot {named:?}: {}",
            load.entries.len(),
            now.entries.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// `what` (determinism): `a` and `b` equal, and flips landed in `a`.
    fn twice<T: PartialEq>(what: &str, a: &T, b: &T, landings: &[usize], skew: bool) -> bool {
        let landed: usize = landings.iter().sum();
        let ok = a == b && (landed > 0 || !skew);
        println!(
            "{what}: the same schedule twice the same {}, {landed} flips landed: {}",
            a == b,
            verdict(ok)
        );
        ok
    }

    /// The `--residency` arm (module header).
    fn residency_arm(cfg: &GlmCfg, inputs: &PlanInputs) -> Result<bool, GateError> {
        if let Some(why) = tier::two_cards_lack()? {
            tier::defer_for_room(&RESIDENCY_CLAUSES, &why)?;
            return Ok(true);
        }
        let lever = Residency::parse(GLM_RESIDENCY_UNSET)?;
        let bp = bp_machine(inputs)?;
        let prompt = prompt()?;
        let ids = &prompt[..PROMPT];
        let open_args = || OpenArgs {
            place: Place::Bp.name(),
            machine: bp,
            ctx: CTX,
            mode: StepMode::Graph,
            cfg: cfg.clone(),
        };
        let file = glm5next_tier::open;
        println!("{NAME} --residency: plan (b′) under BLOOMERY_RESIDENCY {GLM_RESIDENCY_UNSET}");
        let mut pass = true;
        {
            let t0 = Instant::now();
            let mut s = open_resident(file()?, open_args(), lever, &mut Quiet)?
                .ok_or("the resident open planned nothing")?;
            tier_on_card(&s, "resident load", t0)?;
            s.model_mut().body_parts(NAME)?.2.log_residency(0);
            let load = tier_held(&s)?;
            let tier_layers = tier_layers_of(&s)?;
            let a = history(&mut s, ids);
            let b = history(&mut s, ids);
            match (a, b) {
                (Ok((a, sent)), Ok((b, _))) => {
                    tier::sc(RES_TWICE)?;
                    pass &= twice("res-twice", &a, &b, &a.landings, glm5next_tier::skew()?);
                    pass &= sent_every("residency", sent.as_ref(), &tier_layers, false);
                }
                (a, b) => {
                    let e = a.err().or(b.err()).map(|e| e.to_string());
                    println!(
                        "FAIL res-twice: a history: error \"{}\"",
                        e.unwrap_or_default()
                    );
                    pass = false;
                }
            }
            pass &= held(RES_TIER_FIXED, tier_fixed(RES_TIER_FIXED, &s, &load));
        }
        {
            let t0 = Instant::now();
            let mut s = open_nextn(file()?, open_args(), lever, &mut Quiet)?
                .ok_or("the NextN open planned nothing")?;
            tier_on_card(&s, "resident NextN load", t0)?;
            s.model_mut().body_parts(NAME)?.2.log_residency(0);
            let load = tier_held(&s)?;
            let tier_layers = tier_layers_of(&s)?;
            let a = drafted(&mut s, ids);
            let b = drafted(&mut s, ids);
            match (a, b) {
                (Ok((a, sent)), Ok((b, _))) => {
                    tier::sc(RES_MTP_TWICE)?;
                    pass &= twice("res-mtp-twice", &a, &b, &a.landings, glm5next_tier::skew()?);
                    pass &= sent_every("residency drafted", sent.as_ref(), &tier_layers, false);
                }
                (a, b) => {
                    let e = a.err().or(b.err()).map(|e| e.to_string());
                    println!(
                        "FAIL res-mtp-twice: a drafted history: error \"{}\"",
                        e.unwrap_or_default()
                    );
                    pass = false;
                }
            }
            pass &= held(
                RES_MTP_TIER_FIXED,
                tier_fixed(RES_MTP_TIER_FIXED, &s, &load),
            );
        }
        Ok(pass)
    }

    // ------------------------------------------------ NextN beside the tier

    /// `np` with the next-token layer's routed gate stack made a routed row
    /// whose expert 0 sits on the tier card: the plan `nextn-refuse` loads.
    /// `model` is the target's tensors with that stack's role routed.
    fn nextn_on_tier_plan<'a>(
        np: &NextnPlan<'a>,
        model: &'a placement::ModelTensors,
        nextn: &NextnInputs,
    ) -> Result<NextnPlan<'a>, GateError> {
        let name = names::ffn_gate_exps(nextn.index);
        let i = model
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| format!("the target's tensors hold no {name}"))?;
        let mut plan = np.plan.clone();
        plan.model = model;
        let row = plan
            .rows
            .iter_mut()
            .find(|r| r.tensor == i)
            .ok_or_else(|| format!("the plan has no row of {name}"))?;
        *row = Row {
            tensor: i,
            segments: vec![Segment {
                device: Device::Card(plan.machine.cards.len()),
                format: Format::Unused,
                experts: Some(ExpertList::new(vec![0], model.experts)?),
                resident_bytes: 0,
            }],
            read_bytes: 0,
            stage: 0,
        };
        Ok(NextnPlan {
            plan,
            nextn: np.nextn.clone(),
            arena_bytes: np.arena_bytes,
            headroom_bytes: np.headroom_bytes,
            host_headroom_bytes: np.host_headroom_bytes,
        })
    }

    /// `nextn-refuse` (module header).
    fn nextn_refuse(
        np: &NextnPlan<'_>,
        inputs: &PlanInputs,
        nextn: &NextnInputs,
        cfg: &GlmCfg,
    ) -> Result<bool, GateError> {
        let mut model = np.plan.model.clone();
        let name = names::ffn_gate_exps(nextn.index);
        let t = model
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .ok_or_else(|| format!("the target's tensors hold no {name}"))?;
        if t.layer != Some(nextn.index) {
            return Err(format!("{name} is on layer {:?}, not {}", t.layer, nextn.index).into());
        }
        t.role = Role::RoutedExperts;
        let doctored = nextn_on_tier_plan(np, &model, nextn)?;
        let file = glm5next_tier::open()?;
        let t0 = Instant::now();
        let opened = Body::open_placed_nextn_with(
            file,
            &doctored,
            inputs,
            nextn,
            0,
            cfg.host,
            Residency::Off,
        );
        let secs = t0.elapsed().as_secs_f64();
        let (ok, why) = match opened {
            Err(e) => {
                let text = e.to_string();
                (
                    text.contains(NEXTN_ON_TIER)
                        && text.contains(TIER_BEFORE_UPLOAD)
                        && secs < REFUSE_BOUND_S,
                    text,
                )
            }
            Ok(_) => (false, "the open loaded".to_string()),
        };
        println!(
            "nextn-refuse: layer {}'s expert 0 on the tier: the open in {secs:.1} s — {why}: {}",
            nextn.index,
            verdict(ok)
        );
        Ok(ok)
    }

    /// The reference NextN load: `np`, whose stage card holds the union, on
    /// card 0 with no tier.
    fn open_union_nextn(
        np: &NextnPlan<'_>,
        inputs: &PlanInputs,
        nextn: &NextnInputs,
        cfg: &GlmCfg,
    ) -> Result<Session<Body>, GateError> {
        let t0 = Instant::now();
        let file = glm5next_tier::open()?;
        let mut model =
            Body::open_placed_nextn_with(file, np, inputs, nextn, 0, cfg.host, Residency::Off)?;
        model.set_mode(StepMode::Graph);
        if !model.body(NAME)?.hybrid().tiers().is_empty() {
            return Err("the reference NextN load holds a tier card".into());
        }
        let s = Loaded::from_model(model, cfg.clone(), u32::try_from(np.plan.ctx_max)?)
            .ready(&mut Quiet)?;
        println!(
            "reference NextN load in {:.1} s: {} ({} B) holds the union, no tier",
            t0.elapsed().as_secs_f64(),
            s.model().gpu().device_name()?,
            s.model().resident_bytes(),
        );
        Ok(s)
    }

    /// `nextn-stage` (module header): the next-token layer's map row holds no
    /// tier and no card entry, the windows enqueued no tier batch service,
    /// and they sent every tier layer a routed slot.
    fn nextn_stage(
        s: &Session<Body>,
        nextn: usize,
        windows: Option<&Sent>,
        tier_layers: &[usize],
    ) -> Result<bool, GateError> {
        let map = s.model().body(NAME)?.hybrid().slots();
        let (on_tier, on_card) = (map.on_tier(nextn)?, map.on_card(nextn)?);
        let batch = windows.map(|w| w.stats.served);
        let ok = on_tier == 0 && on_card == 0 && batch == Some(0);
        println!(
            "nextn-stage: layer {nextn}'s row: {on_tier} tier, {on_card} card entries; tier batch \
             services in the windows {batch:?}: {}",
            verdict(ok)
        );
        Ok(ok && sent_every("nextn windows", windows, tier_layers, false))
    }

    /// The `--nextn` arm (module header).
    fn nextn_arm(cfg: &GlmCfg, inputs: &PlanInputs) -> Result<bool, GateError> {
        const NEXTN_CLAUSES: [&str; 4] = [NEXTN_REFUSE, NEXTN_BITS_KEPT, NEXTN_BITS, NEXTN_STAGE];
        if let Some(why) = tier::two_cards_lack()? {
            tier::defer_for_room(&NEXTN_CLAUSES, &why)?;
            return Ok(true);
        }
        let nextn = NextnInputs::read(inputs)?;
        let bp = bp_machine(inputs)?;
        let two = bp(inputs.model.layers);
        let np = inputs.plan_nextn(&two, u64::try_from(CTX)?, &cfg.place, &nextn)?;
        println!(
            "{NAME} --nextn: NextN plan (b′): stage {} experts, tier {} experts, host {} experts; \
             layer {} after the trunk",
            np.plan.cards[0].experts,
            np.plan.cards.get(1).map_or(0, |c| c.experts),
            np.plan.host.experts,
            nextn.index
        );
        let mut pass = held(NEXTN_REFUSE, nextn_refuse(&np, inputs, &nextn, cfg));
        // The reference holds the union on the stage card alone ([`NEXTN_REFUSE`] loads no union):
        // a card without those bytes leaves the arm's other clauses by name before [`union_plan`]
        // refuses it.
        if let Some(why) = tier::union_lack_of(&np.plan) {
            tier::defer_for_room(&NEXTN_CLAUSES[1..], &why)?;
            return Ok(pass);
        }
        let prompt = prompt()?;
        let ids = &prompt[..PROMPT];
        let flat = Machine {
            tiers: Vec::new(),
            ..two.clone()
        };
        let unp = NextnPlan {
            plan: union_plan(&np.plan, &flat)?,
            nextn: np.nextn.clone(),
            arena_bytes: np.arena_bytes,
            headroom_bytes: np.headroom_bytes,
            host_headroom_bytes: np.host_headroom_bytes,
        };
        let want = {
            let mut s = open_union_nextn(&unp, inputs, &nextn, cfg)?;
            drafted(&mut s, ids)?.0
        };
        let t0 = Instant::now();
        let args = OpenArgs {
            place: Place::Bp.name(),
            machine: bp,
            ctx: CTX,
            mode: StepMode::Graph,
            cfg: cfg.clone(),
        };
        let file = glm5next_tier::open()?;
        let mut s = open_nextn(file, args, Residency::Off, &mut Quiet)?
            .ok_or("the NextN open planned nothing")?;
        tier_on_card(&s, "NextN load", t0)?;
        let tier_layers = tier_layers_of(&s)?;
        let (got, windows) = drafted(&mut s, ids)?;
        let rejected = got.windows.iter().filter(|&&(p, k)| p && k == 1).count();
        let accepted = got.windows.iter().filter(|&&(p, k)| p && k == PAIR).count();
        let differ = got
            .tokens
            .iter()
            .zip(&want.tokens)
            .position(|(a, b)| a != b);
        let bits = got.tokens == want.tokens && got.windows == want.windows;
        let accepts = tier::premise(NEXTN_BITS_KEPT, Tag::FileBound, accepted > 0)?;
        let ok = bits && accepts && rejected > 0;
        tier::sc(NEXTN_BITS)?;
        println!(
            "nextn-bits: {} ids in {} windows, the reference's {} ids in {} windows, the same \
             {bits} (first id apart {differ:?}); {accepted} drafts kept, {rejected} rejected: {}",
            got.tokens.len(),
            got.windows.len(),
            want.tokens.len(),
            want.windows.len(),
            verdict(ok)
        );
        pass &= ok;
        pass &= held(
            NEXTN_STAGE,
            nextn_stage(&s, nextn.index, windows.as_ref(), &tier_layers),
        );
        Ok(pass)
    }

    // ------------------------------------------------ the tier on a node

    /// Plan (b′)'s machine over `stage` and `tier` (a card and the prompt batch's card bytes
    /// it holds), which may be one device: the stage card for `layers` layers, the tier card
    /// beside it, and the host's rows of it. `Place::machine` refuses a tier on the stage's
    /// own device (`workstation::check_holding`); the planner's card budget, which the
    /// gate sets, is what splits one device between the two; the node's tier is then another
    /// process's bytes on the stage's device, which the device-wide card reading cannot tell
    /// from the stage's own (`bloomery_gpu::card_bytes`, `unmeasured_why`), so the stage card
    /// names that holder. With no `tier` the machine is the stage card and the host alone,
    /// which the batch's host serves every expert past the stage's from.
    /// `checkpoints` is the host reserve of the sequence's checkpoints, as `glm_machine`
    /// declares it.
    fn node_machine(
        layers: usize,
        stage: CardSpec,
        tier: Option<(CardSpec, TierBatchBytes)>,
        checkpoints: u64,
    ) -> Machine {
        let stage = match tier {
            Some((tier, _)) if stage.device == tier.device => CardSpec {
                held_by: Some("the node's tier_server, this device (a loopback node)"),
                ..stage
            },
            _ => stage,
        };
        let mut m = workstation::plan_on(stage, layers);
        if let Some((tier, batch)) = tier {
            m.tiers.push(workstation::tier_card(tier, batch));
            m.host_mut()
                .reserves
                .push((workstation::TIER_BATCH_HOST_RESERVE.to_string(), batch.host));
        }
        m.host_mut()
            .reserves
            .push((CHECKPOINTS_RESERVE.to_owned(), checkpoints));
        m
    }

    /// From a reset, the call of [`CALL_PROMPT`] ids as one prompt batch: its token and logits
    /// row.
    fn call(m: &mut Glm5nextModel, prompt: &[u32]) -> Result<(u32, Vec<f32>), GateError> {
        m.reset()?;
        let token = feed(m, &prompt[..CALL_PROMPT])?;
        Ok((token, m.logits()?))
    }

    /// The call leg of the load the node load's batch must equal ([`NODE_CALL`]): this
    /// process's stage card with no tier, the host serving every expert past the stage's. A
    /// node's tier has no block leg, so the node load's batch serves its experts from the host
    /// the same way, and the stage card keeps the same experts under the same budget.
    fn node_reference(cfg: &GlmCfg, inputs: &PlanInputs) -> Result<(u32, u64), GateError> {
        let place = Place::by_cards(&bloomery_gpu_gates::gpu_census::census()?)?;
        let stage = *place
            .card_specs()?
            .first()
            .ok_or("the placement names no stage card")?;
        let checkpoints = checkpoints_pinned(
            Seqs::priced(1, checkpoint_price(inputs)?),
            u64::try_from(CTX)?,
        )?;
        let machine = node_machine(inputs.model.layers, stage, None, checkpoints);
        let plan = inputs.plan_lanes(&machine, u64::try_from(CTX)?, &cfg.place, KdaLanes::Two)?;
        let mut s = open_union(&plan, inputs, cfg, "the stage's experts, the host the rest")?;
        let (token, row) = call(s.model_mut(), &prompt()?)?;
        Ok((token, fnv_row(&row)))
    }

    /// The device the node arm's node serves: the tier card of the placement the cards in view
    /// offer ([`Place::by_cards`]), so the node's census lists that card alone
    /// ([`on_device`]). `None` when one card is in view: the node's census is that card whole.
    fn node_device() -> Result<Option<[u8; 16]>, GateError> {
        let place = Place::by_cards(&bloomery_gpu_gates::gpu_census::census()?)?;
        Ok(place
            .card_specs()?
            .get(1)
            .and_then(|tier| tier.device)
            .map(|d| d.uuid))
    }

    /// The node run (`--node0`, module header): the plan with its tier on the node
    /// `BLOOMERY_TIER_NODES` names, `node_load` and `node_batch` decided here and printed
    /// as [`RESULT`] lines for the parent. A refused batch ends the run with the
    /// refusal, after the `node_load` line.
    fn node_run(cfg: &GlmCfg, inputs: &PlanInputs) -> Result<(), GateError> {
        let prompt = prompt()?;
        let place = Place::Bp.on_host()?;
        let specs = place.card_specs()?;
        let &[stage, tier] = specs.as_slice() else {
            return Err(format!(
                "--place {}: the node arm takes a stage card and one tier card",
                place.name()
            )
            .into());
        };
        let batch = place::tier_batch(inputs)?;
        let checkpoints = checkpoints_pinned(
            Seqs::priced(1, checkpoint_price(inputs)?),
            u64::try_from(CTX)?,
        )?;
        let machine = move |layers| node_machine(layers, stage, Some((tier, batch)), checkpoints);
        let mut s = open_two(machine, cfg, TierAt::Node)?;
        let tier_layers = tier_layers_of(&s)?;
        let load_ok = !tier_layers.is_empty();
        println!(
            "{NODE_LOAD}: the node tier holds experts on {} layers: {}",
            tier_layers.len(),
            verdict(load_ok)
        );
        println!("{RESULT} {NODE_LOAD} {}", verdict(load_ok));

        let m = s.model_mut();
        let (first, row) = call(m, &prompt)?;
        println!("{CALL} {first} {:016x}", fnv_row(&row));
        let mut leg = Leg::default();
        leg.tokens.push(first);
        leg.logits.push(row);
        let mut tok = first;
        for _ in 0..NODE_STEPS {
            tok = step(m, tok, &mut leg)?;
        }
        let inside = leg.tokens.iter().all(|&t| t < N_VOCAB);
        let finite = leg.logits.iter().flatten().all(|x| x.is_finite());
        let batch_ok = inside && finite && leg.tokens.len() == NODE_STEPS + 1;
        println!(
            "{NODE_BATCH}: the batch of {CALL_PROMPT} ids and {NODE_STEPS} steps over the node tier gave tokens \
             {:?}; every id inside the vocabulary {inside}, every logit finite {finite}: {}",
            leg.tokens,
            verdict(batch_ok)
        );
        println!("{RESULT} {NODE_BATCH} {}", verdict(batch_ok));
        Ok(())
    }

    /// The node arm's node (`--node-serve`): GLM's tier service on a free loopback port with no
    /// model file, so the open it serves is fed by the load's rows, until the load closes.
    fn node_serve() -> Result<(), GateError> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        println!("{LISTENING}{}", listener.local_addr()?);
        std::io::stdout().flush()?;
        bloomery_gpu::host::node::serve_on(
            &listener,
            None,
            &[bloomery_gpu_glm5next::NODE_FAMILY],
            |words| println!("{words}"),
            |fed| println!("{fed}"),
        )?;
        println!("node 0 closed the load");
        Ok(())
    }

    /// What the node run printed and how it ended: its stdout's lines, and the line that
    /// says why it failed when its exit was not 0.
    struct NodeRun {
        lines: Vec<String>,
        failure: Option<String>,
    }

    /// One run of this binary as the node arm's load: `BLOOMERY_TIER_NODES` naming the
    /// node `addr` and the link TCP in its environment alone, its stdout read to the end
    /// within [`NODE_RUN_BOUND`]. The run does not claim the card hold its parent keeps
    /// ([`bloomery_gpu_gates::card_bytes::HELD`]): its stage shares the device with the
    /// node, so its card reading is unmeasured by name, a record there and a refusal here.
    fn node_child(addr: SocketAddr) -> Result<NodeRun, GateError> {
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.arg(NODE0)
            .env(TIER_NODES, addr.to_string())
            .env(TIER_LINK, "tcp")
            .env_remove(bloomery_gpu_gates::card_bytes::HELD);
        let mut p = Proc::spawn(cmd, "node 0")?;
        let end = Instant::now() + NODE_RUN_BOUND;
        let mut lines = Vec::new();
        loop {
            match p.next_line(end.saturating_duration_since(Instant::now())) {
                Ok(l) => lines.push(l),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(
                        format!("node 0: not done within {} s", NODE_RUN_BOUND.as_secs()).into(),
                    );
                }
            }
        }
        let status = p
            .wait_within(LINE_WITHIN)?
            .ok_or("node 0: closed its output and did not exit")?;
        let failure =
            (!status.success()).then(|| format!("node 0: {status}; stderr: {}", p.stderr()));
        Ok(NodeRun { lines, failure })
    }

    /// The verdict word of the node run's `clause` line, `None` when it printed none.
    fn node_result<'a>(run: &'a NodeRun, clause: &str) -> Option<&'a str> {
        let prefix = format!("{RESULT} {clause} ");
        run.lines
            .iter()
            .find_map(|l| l.strip_prefix(&prefix))
            .map(str::trim)
    }

    /// `node_call_bits`: the node load's call leg ([`CALL`]) is the reference's ([`node_reference`])
    /// token and logits row, bit for bit. A host that drops or sums wrongly the experts of a
    /// layer the node homes moves the row.
    fn node_call_bits(
        want: Result<(u32, u64), GateError>,
        run: &NodeRun,
    ) -> Result<bool, GateError> {
        let (want_token, want_fnv) = want?;
        if let Some(why) = &run.failure {
            return Err(why.clone().into());
        }
        let got = run
            .lines
            .iter()
            .find_map(|l| l.strip_prefix(CALL))
            .ok_or_else(|| format!("{NODE_CALL}: the node run printed no call line"))?;
        let (token, fnv) = got
            .trim()
            .split_once(' ')
            .ok_or_else(|| format!("{NODE_CALL}: the call line {got:?} is not `<token> <fnv>`"))?;
        let (token, fnv) = (token.parse::<u32>()?, u64::from_str_radix(fnv, 16)?);
        let ok = token == want_token && fnv == want_fnv;
        println!(
            "{NODE_CALL}: the call of {CALL_PROMPT} ids over the node tier read token {token}, logits \
             fnv1a64={fnv:016x}; the stage-only load's read {want_token}, fnv1a64={want_fnv:016x}: {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// The node arm (module header): the reference load ([`node_reference`]), this binary's own
    /// node on a free loopback port with no model file ([`node_serve`]) pinned to one device
    /// ([`node_device`]), the node run against it ([`node_child`]), and the clauses.
    fn node_arm(cfg: &GlmCfg, inputs: &PlanInputs) -> Result<bool, GateError> {
        if let (Tier::Real, Some(why)) = (Tier::from_env()?, tier::two_cards_lack()?) {
            tier::defer_for_room(&NODE_CLAUSES, &why)?;
            return Ok(true);
        }
        if !bloomery_levers::tier_nodes()?.is_empty() {
            return Err(
                format!("{TIER_NODES} is set: the node arm sets it for its run alone").into(),
            );
        }
        // The reference load comes first and ends before the node starts: both are bytes of
        // the one device on a machine of one card.
        let want = node_reference(cfg, inputs);
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.arg(NODE_SERVE)
            .env_remove(TIER_NODES)
            .env_remove(CARD_BUDGET)
            .env_remove(HOST_POPULATE)
            .env_remove(HOST_LOCK)
            .env_remove(CARD_DONTNEED);
        if let Some(uuid) = node_device()? {
            on_device(&mut cmd, &uuid);
        }
        let (mut server, addr) = tier_server(cmd, "node")?;
        println!(
            "{NAME}: the node (pid {}) serves on {addr}, fed",
            server.id()
        );
        let run = node_child(addr);
        let fed = server.wait_line("fed open: ", LINE_WITHIN).is_ok();
        let closed = matches!(run, Ok(NodeRun { failure: None, .. }))
            .then(|| server.wait_within(LINE_WITHIN))
            .transpose()?
            .flatten()
            .is_some_and(|s| s.success());
        drop(server);
        let run = run?;
        let load = node_result(&run, NODE_LOAD).map(|v| fed && v == verdict(true));
        println!(
            "{NODE_LOAD}: the node printed its fed open {fed}; the run's tier holds experts {load:?}; the node \
             exited 0 once the load closed {closed}"
        );
        let mut pass = held(
            NODE_LOAD,
            load.ok_or_else(|| format!("{NODE_LOAD}: the node run printed no result").into()),
        );
        pass &= held(
            NODE_BATCH,
            match &run.failure {
                Some(why) => Err(why.clone().into()),
                None => node_result(&run, NODE_BATCH)
                    .map(|v| v == verdict(true))
                    .ok_or_else(|| format!("{NODE_BATCH}: the node run printed no result").into()),
            },
        );
        pass &= held(NODE_CALL, node_call_bits(want, &run));
        // A node that outlives a clean load is the node's fault (its close is a clause of
        // its own load): only a run that ended cleanly owes it.
        Ok(pass && (closed || run.failure.is_some()))
    }

    // ------------------------------------------------ the load record's cards

    /// The binary's first record of `kind` of a short run of `ids` under
    /// `args`: `generate_glm5next` beside this one, its stdout read whole by
    /// its kinds, an error naming the run on a non-zero exit.
    fn child_record(
        kind: &'static record::Kind,
        args: &[&str],
        ids: &[u32],
    ) -> Result<Fields, GateError> {
        let exe = std::env::current_exe()?.with_file_name("generate_glm5next");
        let tokens: Vec<String> = ids.iter().map(u32::to_string).collect();
        let out = std::process::Command::new(&exe)
            .args(args)
            .arg("--tokens")
            .arg(tokens.join(","))
            .arg("-n")
            .arg("2")
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
        if !out.status.success() {
            return Err(format!(
                "generate_glm5next {}: {}; stderr: {}",
                args.join(" "),
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            )
            .into());
        }
        let stdout = String::from_utf8(out.stdout)?;
        let log = record::Log::of(&stdout, record::GENERATE_GLM5NEXT)
            .named(format!("generate_glm5next {}", args.join(" ")));
        Ok(log.one(kind)?)
    }

    /// The `load` record `generate_glm5next --place <place>` prints: a short
    /// child run of `ids` ([`Self::child_record`]).
    fn load_record(place: &str, ids: &[u32]) -> Result<Fields, GateError> {
        child_record(&record::LOAD_GENERATOR, &["--place", place], ids)
    }

    /// The `place unset` record a child run with no `--place` prints: the
    /// common rule's choice on this process's cards ([`Self::child_record`]).
    fn unset_record(ids: &[u32]) -> Result<Fields, GateError> {
        child_record(&record::PLACE_UNSET, &[], ids)
    }

    /// Whether `load`'s `cards` are exactly `want`, in order: each the
    /// driver's name of the device the placement resolved, each space
    /// written `_` (`generate::with_cards`).
    fn cards_named(load: &Fields, want: &[String]) -> Result<bool, ReadError> {
        Ok(load.csv("cards")? == want.iter().map(String::as_str).collect::<Vec<_>>())
    }

    /// The record words of `place`'s cards on this process's devices: the
    /// driver's name of each device it resolves to, spaces written `_`.
    fn card_words(place: Place) -> Result<Vec<String>, GateError> {
        let census = bloomery_gpu::census()?;
        place
            .on(&census)?
            .card_specs()?
            .iter()
            .map(|s| {
                census
                    .iter()
                    .find(|d| s.device.is_some_and(|dev| dev.uuid == d.uuid))
                    .map(|d| d.name.replace(' ', "_"))
                    .ok_or_else(|| format!("{}: no census device is the plan's", s.name).into())
            })
            .collect()
    }

    /// `records` (module header): the cards each placement's load record
    /// names, read as records.py reads a csv field, against the driver names
    /// of the devices the placement resolves to, in order; and the same
    /// check on the line with its first card's name grown by one letter
    /// inside the brackets, which must be red.
    fn records_arm(levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let prompt = prompt()?;
        let ids = &prompt[..RECORD_TOKENS];
        let mut pass = true;
        let mut child_ctx = None;
        // Plan (b′) takes two cards in view; `--place a` runs on one.
        let two_lack = tier::two_cards_lack()?;
        for place in [Place::A, Place::Bp] {
            if let (false, Some(why)) = (place.tier_cards().is_empty(), &two_lack) {
                tier::defer_for_room(&[RECORDS_BP], why)?;
                continue;
            }
            let want = card_words(place)?;
            let line = held(
                RECORDS,
                load_record(place.name(), ids).and_then(|l| {
                    let named = cards_named(&l, &want);
                    let mutant = l.line().replacen(
                        &format!("cards=[{}", want[0]),
                        &format!("cards=[{}X", want[0]),
                        1,
                    );
                    let mutant = record::Log::of(&mutant, record::GENERATE_GLM5NEXT)
                        .one(&record::LOAD_GENERATOR)?;
                    let mutant_red =
                        mutant.line() != l.line() && cards_named(&mutant, &want) == Ok(false);
                    let tier = l.opt_u64("tier_experts")?;
                    let tier_bytes = l.opt_u64("tier_bytes")?;
                    if !place.tier_cards().is_empty() {
                        // The unset child below plans at the same default
                        // context this `--place bp` child ran: its record is
                        // where the gate reads the figure without restating
                        // the CLI's `--ctx` default.
                        child_ctx = Some(l.u64("ctx")?);
                    }
                    let tier_ok = match place.tier_cards().is_empty() {
                        true => tier.is_none() && tier_bytes.is_none(),
                        false => tier.is_some_and(|n| n > 0),
                    };
                    let ok = named == Ok(true) && mutant_red && tier_ok;
                    println!(
                        "records --place {}: cards {:?} (want {want:?}), a mutant first card red \
                     {mutant_red}, tier_experts {tier:?} tier_bytes {tier_bytes:?}: {}",
                        place.name(),
                        l.csv("cards"),
                        verdict(ok)
                    );
                    if !ok {
                        println!("  {}", l.line());
                    }
                    Ok(ok)
                }),
            );
            pass &= line;
        }
        // A run with no `--place` takes the common rule: on this gate's two
        // cards the offer is `bp`, kept at or past the family's break-even —
        // the `place unset` record names the word, why, the tier's experts
        // in the plan at the child's default context, and the rule's
        // break-even and basis. FAIL-first: a CLI that keeps a placement of
        // its own prints no `place unset` line, and the record read is red.
        // The rule's choice reads the plan's tier experts at the real file's size against the
        // family's break-even: a clause of the real file. The count itself is
        // held to what the same shared question asks on this gate's own
        // census ([`tier_experts_here`]), not a literal: the census moves,
        // the plan's terms move with the code, and this family's literal
        // bands have gone red twice.
        let unset = if let Some(why) = &two_lack {
            tier::defer_for_room(&[RECORDS_UNSET], why)?;
            true
        } else {
            !tier::run_clause(RECORDS_UNSET, Tag::FileBound)?
                || records_unset(levers, ids, child_ctx)
        };
        pass &= unset;
        Ok(pass)
    }

    /// `records-unset` (module header) of the `--place bp` child's context `child_ctx`.
    fn records_unset(
        levers: &bloomery_levers::Levers,
        ids: &[u32],
        child_ctx: Option<u64>,
    ) -> bool {
        reported(
            "records-unset",
            unset_record(ids).and_then(|p| {
                let (place, why) = (p.word("place")?, p.text("why")?);
                let tier = p.opt_u64("tier_experts")?;
                let ctx = child_ctx.ok_or("the --place bp child's load record named no ctx")?;
                let (here, terms) = tier_experts_here(levers, ctx)?;
                let ok = place == "bp"
                    && why == "two cards, tier at or past the break-even"
                    && tier.is_some_and(|t| {
                        (here.saturating_sub(TIER_DRIFT)..=here + TIER_DRIFT).contains(&t)
                            && t >= BREAK_EVEN
                    })
                    && p.opt_u64("break_even")? == Some(BREAK_EVEN)
                    && p.opt_word("basis")? == Some(TIER_BASIS);
                println!(
                    "no --place: place unset place={place} why={why} tier_experts={tier:?} \
                     break_even={:?} basis={:?}: {} (this gate's plan at the child's ctx {ctx} \
                     holds {here} ±{TIER_DRIFT} on its own census; the tier card's terms \
                     {terms})",
                    p.opt_u64("break_even")?,
                    p.opt_word("basis")?,
                    verdict(ok)
                );
                Ok(ok)
            }),
        )
    }

    /// The unset rule's question asked by this gate on its own census, through
    /// the same shared pieces the child's rule runs (`glm_place::tier_experts`:
    /// the offer's machine — its checkpoints reserved at `ctx` — and the plan
    /// the child opens): the child's context `ctx` (its `load` record's), its
    /// plan levers, its draft (`BLOOMERY_DRAFT=mtp` plans the NextN layer
    /// beside the target), one KDA lane (the child runs no `--pair`) and its
    /// slot count (`BLOOMERY_GEN_SLOTS`). The tier card's term list the plan
    /// charged returns beside the count, so a re-pin reads from the log what
    /// moved it.
    fn tier_experts_here(
        levers: &bloomery_levers::Levers,
        ctx: u64,
    ) -> Result<(u64, String), GateError> {
        let offer = Place::by_cards(&bloomery_gpu_gates::gpu_census::census()?)?;
        let inputs = PlanInputs::read(&glm5next_tier::open()?)?;
        let nextn = match levers.draft() {
            Some("mtp") => Some(NextnInputs::read(&inputs)?),
            _ => None,
        };
        let plan_levers = PlanLevers::from_levers(levers)?;
        let slots = levers.gen_slots();
        let machine = glm_machine(
            offer,
            crate::glm_place::tier_batch(offer, &inputs)?,
            slots,
            checkpoint_price(&inputs)?,
            ctx,
        )?(inputs.model.layers);
        let plan = match &nextn {
            None => inputs.plan_slots(&machine, ctx, &plan_levers, KdaLanes::One, slots)?,
            Some(n) => {
                inputs
                    .plan_nextn_slots(&machine, ctx, &plan_levers, n, slots)?
                    .plan
            }
        };
        let tier = plan.tier_n_l.iter().flatten().sum::<u64>();
        let terms = plan
            .cards
            .get(1)
            .map(|t| {
                format!(
                    "[{}]",
                    t.terms()
                        .iter()
                        .map(|(n, b)| format!("{n}={b}"))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            })
            .unwrap_or_else(|| "no tier card".to_owned());
        Ok((tier, terms))
    }
}
