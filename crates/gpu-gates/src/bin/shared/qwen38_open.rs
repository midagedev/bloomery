//! The plan-then-open of a Qwen3.8 (`qwen4exp`) gate's load: the file described, the host's room
//! read or given, the machine for where the routed experts sit (its card route counted in the form
//! this build holds the file's in, its run widened to the whole ubatch when the plan keeps every
//! card expert by it), the plan for the resident slots
//! ([`Open38::plan`]), then the body opened by it and its steps captured as graphs
//! ([`Planned38::open`]). What a gate prints of the plan and of the load stays in the gate: it
//! prints [`PlanFacts`] between the two calls, where the load's own lines to stderr follow it, and
//! times the load itself.
//!
//! Every parameter is a value ([`Open38`]), so a gate that loads another way changes a value, not
//! this code: the card a plan is made on, the cache rows, the ubatch, where the experts sit, the
//! slots, the plan's levers, the host config, the host's room, the residency, the KV cache's
//! format and the MTP draft beside the target.

use std::path::Path;

use bloomery_gpu::arch::qwen3moe::{Body38, Model38, Qwen38Model};
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::kv_format::KvQ8;
use bloomery_gpu::model::StepMode;
use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::generate::{stage_host_page, stage_page};
use bloomery_levers::{HostCfg, KvHost, PassWeights};
use gguf::Split;
use model::arch::models::headpick::HeadSet;
use model::arch::qwen35moe::place::{
    Experts, MtpInputs, PlaceError, PlanInputs, StoreRows, card_route_run, machine_for_route,
    widen_card_route,
};
use model::placement::workstation::{CardSpec, HostNeed, HostRead};
use model::placement::{Device, Machine, Plan, PlanLevers};

/// The file at `path`, opened as a split of architecture `qwen4exp`; any other architecture is
/// refused by name.
pub fn open_split(path: &Path) -> Result<Split, GateError> {
    let file = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if file.architecture() != Some("qwen4exp") {
        return Err(format!(
            "{} is {:?}, not qwen4exp",
            path.display(),
            file.architecture()
        )
        .into());
    }
    Ok(file)
}

/// What a Qwen3.8 load is made from.
#[derive(Clone, Copy)]
pub struct Open38<'a> {
    /// The card the plan is made on.
    pub card: CardSpec,
    /// Cache rows.
    pub ctx: usize,
    /// The ubatch the machine's arenas and the body's walk are sized for.
    pub ub: usize,
    /// Where the routed experts sit: on the host, or on the card's id prefix.
    pub experts: Experts,
    /// Resident sequences the plan counts and the body serves.
    pub slots: usize,
    pub plan_levers: &'a PlanLevers,
    pub host: HostCfg,
    /// The host's room in bytes, given; `None` takes the reading
    /// ([`PlanInputs::room`]).
    pub room: Option<u64>,
    /// The residency machine over the card's routed stacks; [`Residency::Off`] is the load's slot
    /// map for the model's life.
    pub residency: Residency,
    /// The KV cache's format: the plan counts its bytes and the load allocates it.
    pub kv: KvQ8,
    /// Where the K/V planes back their pages (`BLOOMERY_KV_HOST`): the plan's
    /// terms and the load's stores take it.
    pub kv_host: KvHost,
    /// The MTP draft's file, for a load that drafts by it: its head scores the whole vocabulary,
    /// and its store walk runs the least rows at a time ([`StoreRows::Least`]) whatever the card's
    /// room, so that loads of other budgets walk the draft alike. `None` loads the target alone.
    pub mtp: Option<&'a Split>,
}

/// What the plan the load was made by holds, as a gate prints it.
#[derive(Clone, Debug)]
pub struct PlanFacts {
    pub ctx_max: u64,
    /// Routed experts on the host and on the card.
    pub host_experts: u64,
    pub card_experts: u64,
    /// The bytes the plan puts on the card ([`CardTotals::bytes`](model::placement::CardTotals::bytes)),
    /// an MTP draft's with them.
    pub card_bytes: u64,
    /// The layers holding routed experts on the card, and each layer's count.
    pub card_layers: usize,
    pub n_l: Vec<u64>,
    /// The layers the card expert rule keeps on the host whatever the budget (a routed part with
    /// no card kernel, or a down that does not pair with the gate and up: `place::host_only`),
    /// ascending: their `n_l` is 0 under any plan of the card experts.
    pub host_only: Vec<usize>,
    /// The tier the plan reads the PLE table from.
    pub ple_tier: Option<Device>,
    /// The host room the plan was made under, and how it was read.
    pub room: (u64, HostRead),
    /// The host's bytes set aside for the table's rows when it sits on the NVMe tier.
    pub row_reserve_bytes: u64,
    /// What the plan asks of the host's available bytes, with nothing held beside the host set.
    pub host_need: HostNeed,
    /// The tokens one run of the load's card route takes ([`card_route_run`]).
    pub route_run: u64,
}

/// A load made: the model, in graph step mode, and the plan facts it was made by.
pub struct Opened38 {
    pub model: Qwen38Model,
    pub plan: PlanFacts,
}

/// A file described and planned, not yet loaded: a gate prints the plan's facts, then loads
/// ([`Planned38::open`]); the load writes lines of its own to stderr, which a gate's log orders
/// after the plan line.
pub struct Planned38<'a> {
    file: Model38,
    inputs: PlanInputs,
    mtp: Option<MtpInputs>,
    machine: Machine,
    args: Open38<'a>,
    facts: PlanFacts,
}

impl<'a> Open38<'a> {
    /// `file` (a split, or a checkpoint folder: [`Model38`]) described and planned. `describe`,
    /// not `read`, so the chat surface's two coverage items are not refused here; the load
    /// refuses what `ALLOWED` does not name.
    pub fn plan(&self, file: impl Into<Model38>) -> Result<Planned38<'a>, GateError> {
        self.plan_reading(file, PassWeights::File)
    }

    /// [`Open38::plan`] for a load whose prompts read the low-bit dense matrices as `read` names,
    /// the word refused by name where the load cannot run it (`PlanInputs::settle_prompt_twins`).
    /// `plan` is the file's values at every length, whatever an unset `BLOOMERY_PASS_WEIGHTS` runs.
    pub fn plan_reading(
        &self,
        file: impl Into<Model38>,
        read: PassWeights,
    ) -> Result<Planned38<'a>, GateError> {
        let file = file.into();
        let page = stage_page(self.card)?;
        let mut inputs = PlanInputs::describe(file.header())?;
        if let Some(r) = self.room {
            inputs.room = (r, HostRead::Given);
        }
        inputs.kv = inputs.kv.with_kv(self.kv.pair());
        if self.kv_host != KvHost::Off {
            inputs.kv_host_page = Some(stage_host_page(self.card)?);
        }
        let mtp = (self.mtp)
            .map(|draft| MtpInputs::read(draft, file.header(), &inputs, HeadSet::Full))
            .transpose()?
            .map(|m| m.asking(StoreRows::Least));
        let ub = u64::try_from(self.ub)?;
        let form = inputs.route_form(bloomery_gpu::NATIVE_FP4);
        let mut machine = machine_for_route(self.card, inputs.stack(), ub, self.experts, form);
        let ctx = u64::try_from(self.ctx)?;
        inputs.reserve_room(
            &mut machine,
            (ctx, u64::try_from(self.slots)?, mtp.is_some()),
            page,
            self.kv_host,
        )?;
        let on = (Some(read), bloomery_gpu::NATIVE_FP4, self.card.integrated);
        inputs.settle_prompt_twins(&mut machine, ub, on, |_| Ok(()))?;
        let (machine, ()) = widen_card_route(
            machine,
            ub,
            form,
            |m, on| self.plan_of(&inputs, mtp.as_ref(), m).map(|p| on(&p)),
            |_| (),
        )?;
        let plan = self.plan_of(&inputs, mtp.as_ref(), &machine)?;
        let draft_bytes = (mtp.as_ref()).map_or(Ok(0), |m| m.card_bytes_of(ctx, self.slots))?;
        let facts = PlanFacts {
            ctx_max: plan.ctx_max,
            host_experts: plan.host.experts,
            card_experts: plan.cards[0].experts,
            card_bytes: plan.cards[0].bytes() + draft_bytes,
            card_layers: plan.n_l.iter().filter(|&&n| n > 0).count(),
            n_l: plan.n_l.clone(),
            host_only: {
                let mut layers: Vec<usize> =
                    model::placement::accepts::routed_rule(model::arch::qwen35moe::place::PROGRAM)
                        .host_only(&inputs.model)?
                        .iter()
                        .map(|cause| cause.layer)
                        .collect();
                layers.sort_unstable();
                layers.dedup();
                layers
            },
            ple_tier: plan.row_tier()?,
            room: inputs.room.clone(),
            row_reserve_bytes: plan.host.row_reserve_bytes,
            host_need: HostNeed::of(&plan, 0),
            route_run: card_route_run(&machine.cards[0], ub, !machine.tiers.is_empty(), form)?.0,
        };
        drop(plan);
        Ok(Planned38 {
            file,
            inputs,
            mtp,
            machine,
            args: *self,
            facts,
        })
    }

    /// The target's plan of `inputs` on `machine` under these values, with the draft `mtp` beside it.
    fn plan_of<'p>(
        &self,
        inputs: &'p PlanInputs,
        mtp: Option<&'p MtpInputs>,
        machine: &'p Machine,
    ) -> Result<Plan<'p>, PlaceError> {
        inputs.plan_target(
            machine,
            (self.ctx as u64, self.ub as u64),
            self.plan_levers,
            self.experts,
            mtp,
            self.slots,
        )
    }
}

impl Planned38<'_> {
    /// What the plan holds.
    pub fn facts(&self) -> &PlanFacts {
        &self.facts
    }

    /// The load: the same plan made again over the same inputs and machine (deterministic), the
    /// body opened by it and its steps captured as graphs.
    pub fn open(self) -> Result<Opened38, GateError> {
        self.load(false)
    }

    /// [`Planned38::open`] as a server that drafts by a DFlash 2 file opens it: the records and
    /// the step port hold a window of eight rows (`Body38::open_placed_dspark`), where
    /// [`Planned38::open`]'s hold a verify of four.
    pub fn open_dflash2(self) -> Result<Opened38, GateError> {
        self.load(true)
    }

    fn load(self, dflash2: bool) -> Result<Opened38, GateError> {
        let a = self.args;
        let hosted = bloomery_levers::ChurnHosting::Hosted;
        if let (Some(draft), Some(mtp)) = (a.mtp, &self.mtp) {
            if dflash2 {
                return Err("a load that drafts by its MTP layer opens no DFlash 2 draft".into());
            }
            let plan = self.inputs.plan_mtp_with_slots(
                &self.machine,
                (a.ctx as u64, a.ub as u64),
                a.plan_levers,
                mtp,
                a.experts,
                a.slots,
            )?;
            let mut model = Body38::open_placed_mtp_elastic(
                self.file,
                &plan,
                &self.inputs,
                0,
                a.host,
                a.ub,
                draft,
                mtp,
                a.residency,
                hosted,
                a.slots,
                false,
            )?;
            model.set_mode(StepMode::Graph);
            return Ok(Opened38 {
                model,
                plan: self.facts,
            });
        }
        let plan = a.plan_of(&self.inputs, None, &self.machine)?;
        let open = if dflash2 {
            Body38::open_placed_dspark
        } else {
            Body38::open_placed_elastic
        };
        let mut model = open(
            self.file,
            &plan,
            &self.inputs,
            0,
            a.host,
            a.ub,
            a.residency,
            hosted,
            a.slots,
            false,
        )?;
        model.set_mode(StepMode::Graph);
        Ok(Opened38 {
            model,
            plan: self.facts,
        })
    }
}
