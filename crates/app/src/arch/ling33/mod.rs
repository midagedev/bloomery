//! The `bailingmoe3` program's session (Ling 3.3 Flash): [`Batch`] over the placed body, a prompt fed
//! in units of rows ([`bloomery_gpu_ling33::prefill`]), a group of them a walk, and as many resident
//! sequences as the plan counts, each with its own stores and checkpoints ([`ResidentSequences`]). It is
//! generic over the router of the file's expert count, the released file's or the cut's.
//!
//! A delta layer's state stands at one position alone, so a cut goes back to the nearest checkpoint a prompt
//! call took ([`Body::kept`]), not to any position below it.

use std::num::NonZeroUsize;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::reseat::Reseated;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_ling33::draft::pass::MAX_ROWS;
use bloomery_gpu_ling33::prefill::{prefill, prompt_call, set_prefill_group};
use bloomery_gpu_ling33::seq::{self, CHECKPOINT_EVERY, CHECKPOINT_SPARE};
use bloomery_gpu_ling33::{Body, PromptBody, Released, price_slots, verify_bytes};
use bloomery_levers::{BonusPick, HostCfg};
use gguf::Split;
use model::arch::ling33::batch::configure_group;
use model::arch::ling33::place::PlanInputs;
use model::arch::place_hybrid::CheckpointHost;
use model::placement::Plan;
use model::placement::heads::{HeadLayout, model_row_heads};
use runtime::seqstate::Kept;

use super::{Batch, HybridCfg, ResidentSequences, cut_checkpointed};
use crate::Keep;

pub mod dspark;

const WHAT: &str = "bailingmoe3 session";

/// A session of the released Ling 3.3 Flash.
pub type LingSession = crate::Session<Body<Released>>;

/// The prompt group's units priced into the plan's prompt reserve, the checkpoints the body pins into its
/// host term and what the sequences past the first make ([`price_slots`]). The one pricing of a run's plan
/// and of the load's.
pub fn configure(inputs: &mut PlanInputs, group: usize) -> Result<(), GpuError> {
    configure_group(inputs, group).map_err(|e| GpuError::plan(WHAT, e))?;
    inputs.checkpoints = Some(CheckpointHost {
        price: seq::price(&inputs.hp)?,
        past: u64::from(CHECKPOINT_SPARE * CHECKPOINT_EVERY),
    });
    price_slots(inputs)?;
    Ok(())
}

/// The load refused where its `slots` sequences pin other bytes than its plan counted, each the ledger the
/// first one holds: the host's room was read against the plan's.
fn checkpoints_counted<R: RouterEntry>(
    body: &Body<R>,
    inputs: &PlanInputs,
    (ctx, slots): (u64, NonZeroUsize),
) -> Result<(), GpuError> {
    let ledger = body.checkpoints();
    let pins = ledger
        .bytes()
        .saturating_mul((ledger.capacity() * slots.get()) as u64);
    let counted = inputs
        .checkpoints
        .map_or(Ok(0), |c| c.bytes(ctx, slots))
        .map_err(|e| GpuError::plan(WHAT, e))?;
    if pins == counted {
        return Ok(());
    }
    Err(GpuError::Shape {
        what: WHAT,
        detail: format!("the checkpoints pin {pins} B on the host; the plan counted {counted} B"),
    })
}

impl<R: RouterEntry> Batch for Body<R> {
    type Inputs = PlanInputs;
    type Sequences = ResidentSequences;

    const WHAT: &'static str = WHAT;

    fn read(file: &Split) -> Result<PlanInputs, GpuError> {
        PlanInputs::read(file).map_err(|e| GpuError::plan(WHAT, e))
    }

    fn configure(inputs: &mut PlanInputs, cfg: &HybridCfg) -> Result<(), GpuError> {
        configure(inputs, cfg.group)
    }

    /// The load makes one sequence of the `slots` its plan counts; the session adds the rest
    /// ([`ResidentSequences`]).
    fn open_placed(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        word: Residency,
        slots: NonZeroUsize,
    ) -> Result<GpuModel<Body<R>>, GpuError> {
        let file = crate::split_of(file, WHAT)?;
        let m = Body::open_placed_slots(file, (plan, slots), inputs, 0, host, word)?;
        checkpoints_counted(m.body(WHAT)?, inputs, (plan.ctx_max, slots))?;
        Ok(m)
    }

    fn set_route_dials(
        m: &mut GpuModel<Self>,
        dials: &RouteDials,
        drafted: bool,
    ) -> Result<(), GpuError> {
        let (gpu, w, body) = m.body_parts(WHAT)?;
        body.set_route_dials((gpu, w), dials, drafted)
    }

    fn route_bonus(m: &GpuModel<Self>) -> Option<BonusPick> {
        m.body(WHAT).ok().and_then(Body::route_bonus)
    }

    /// [`PromptBody::arm_reseat`].
    fn set_reseat(m: &mut GpuModel<Self>, set: Option<u32>) -> Result<(), GpuError> {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.arm_reseat(gpu, set)
    }

    fn reseat_word(m: &GpuModel<Self>) -> Option<String> {
        Some(m.body(WHAT).ok()?.units().reseat_word())
    }

    fn take_reseat(m: &mut GpuModel<Self>) -> Option<Reseated> {
        let (_, _, body) = m.body_parts(WHAT).ok()?;
        body.parts().units.take_reseat()
    }

    /// [`Batch::open_placed`]: the inputs' verify term, which [`Batch::configure_draft`] set, makes the
    /// draft's verify.
    fn open_placed_drafted(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        word: Residency,
        slots: NonZeroUsize,
    ) -> Result<GpuModel<Body<R>>, GpuError> {
        <Body<R> as Batch>::open_placed(file, plan, inputs, host, word, slots)
    }

    /// A draft beside the file runs the body's verify, whose bytes the plan keeps ([`verify_bytes`]) with
    /// the head of each width a window captures.
    fn configure_draft(inputs: &mut PlanInputs) -> Result<(), GpuError> {
        let heads = model_row_heads(&inputs.model, true, HeadLayout::One, 2..=MAX_ROWS)
            .map_err(|e| GpuError::plan(WHAT, format!("the verify's heads: {e}")))?;
        inputs.verify_reserve = verify_bytes(inputs)? + heads.bytes();
        Ok(())
    }

    fn batch(
        gpu: &Gpu,
        w: &Weights,
        body: &mut Body<R>,
        head: &mut Head,
        ids: &[u32],
        at: u32,
    ) -> Result<bool, GpuError> {
        prefill((gpu, w), body, head, ids, at)
    }

    /// [`set_prefill_group`].
    fn group(m: &mut GpuModel<Body<R>>, g: usize) -> Result<bool, GpuError> {
        set_prefill_group(m, g)
    }

    /// [`prompt_call`].
    fn prompt(m: &mut GpuModel<Body<R>>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_call(m, ids)
    }

    fn keepable(m: &GpuModel<Body<R>>, n: u32) -> u32 {
        <Body<R> as Keep>::kept(m, n).at
    }

    /// [`Body::kept`].
    fn kept(m: &GpuModel<Body<R>>, n: u32) -> Kept {
        m.body(WHAT)
            .map_or_else(|_| Kept::rule(n, m.pos(), 0), |b| b.kept(n, m.pos()))
    }

    fn cut(m: &mut GpuModel<Body<R>>, n: u32) -> Result<(), GpuError> {
        cut_checkpointed(m, n)
    }
}
