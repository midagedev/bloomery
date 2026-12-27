//! The `glm_loop` program's session: [`Batch`] over the placed body, one sequence, a prompt fed in
//! units of rows ([`bloomery_gpu_glmloop::prefill`]), a group of them a walk.
//!
//! A cut keeps the positions below it while the ring behind each looped layer's rows still holds the
//! window a later step reads; a deeper one goes back to the nearest checkpoint a prompt call took
//! ([`bloomery_gpu_glmloop::rings`]), at its ends, inside it and where its caller says a user's message opens
//! ([`Body::turns_of`]).

use std::num::NonZeroUsize;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::reseat::Reseated;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_glmloop::prefill::{prefill, prompt_call, set_prefill_group};
use bloomery_gpu_glmloop::{Body, PromptBody, rings};
use bloomery_levers::{BonusPick, HostCfg};
use gguf::Split;
use model::arch::glm_loop::place::{self, PlanInputs};
use model::arch::place_hybrid::CheckpointHost;
use model::placement::Plan;
use runtime::seqstate::Kept;

use super::{Batch, HybridCfg, SingleSequence, cut_checkpointed};
use crate::Keep;

const WHAT: &str = "glm_loop session";

/// What a load of prompt groups of `group` units takes beside its stores, into the plan: the units on the
/// card ([`place::configure_group`]) and the sequence's checkpoints on the host
/// ([`rings::checkpoint_host`]), whose rows are in the cache's form, so after that is set. The one pricing of a
/// run's plan and of the load's, which refuses a plan that counted none ([`planned_pins`]) or fewer bytes
/// ([`counted`]).
pub fn configure(inputs: &mut PlanInputs, group: usize) -> Result<(), GpuError> {
    place::configure_group(inputs, group).map_err(|e| GpuError::plan(WHAT, e))?;
    inputs.checkpoints = Some(rings::checkpoint_host(inputs)?);
    Ok(())
}

/// The host bytes a plan at `ctx` positions counted for the sequence's checkpoints. Every load pins them, so
/// inputs that price none ([`configure`] left out) are refused by name.
fn planned_pins(checkpoints: Option<CheckpointHost>, ctx: u64) -> Result<u64, GpuError> {
    let Some(planned) = checkpoints else {
        return Err(GpuError::shape(
            WHAT,
            "the plan counts no checkpoints, which the load pins on the host: its inputs were not priced",
        ));
    };
    planned
        .bytes(ctx, NonZeroUsize::MIN)
        .map_err(|e| GpuError::plan(WHAT, e))
}

/// Refused by name where the loaded sequence's checkpoints pin more than the `planned` bytes: the host's room
/// was read against the plan's.
fn counted(pins: u64, planned: u64) -> Result<(), GpuError> {
    if pins <= planned {
        return Ok(());
    }
    Err(GpuError::shape(
        WHAT,
        format!(
            "the sequence's checkpoints pin {pins} B on the host; the plan counted {planned} B"
        ),
    ))
}

impl Batch for Body {
    type Inputs = PlanInputs;
    type Sequences = SingleSequence;

    const WHAT: &'static str = WHAT;

    fn read(file: &Split) -> Result<PlanInputs, GpuError> {
        PlanInputs::read(file).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// [`configure`].
    fn configure(inputs: &mut PlanInputs, cfg: &HybridCfg) -> Result<(), GpuError> {
        configure(inputs, cfg.group)
    }

    fn open_placed(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        word: Residency,
        _slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        let file = crate::split_of(file, WHAT)?;
        let planned = planned_pins(inputs.checkpoints, plan.ctx_max)?;
        let m = Body::open_placed_with(file, plan, inputs, 0, host, word)?;
        let ledger = m.body(WHAT)?.checkpoints();
        counted(ledger.bytes() * ledger.capacity() as u64, planned)?;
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

    fn batch(
        gpu: &Gpu,
        w: &Weights,
        body: &mut Body,
        head: &mut Head,
        ids: &[u32],
        at: u32,
    ) -> Result<bool, GpuError> {
        prefill(gpu, w, body, head, ids, at)
    }

    /// [`set_prefill_group`].
    fn group(m: &mut GpuModel<Body>, g: usize) -> Result<bool, GpuError> {
        set_prefill_group(m, g)
    }

    /// [`prompt_call`].
    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_call(m, ids)
    }

    fn keepable(m: &GpuModel<Body>, n: u32) -> u32 {
        <Body as Keep>::kept(m, n).at
    }

    /// [`Body::kept`].
    fn kept(m: &GpuModel<Body>, n: u32) -> Kept {
        m.body(WHAT)
            .map_or_else(|_| Kept::rule(n, m.pos(), 0), |b| b.kept(n, m.pos()))
    }

    fn cut(m: &mut GpuModel<Body>, n: u32) -> Result<(), GpuError> {
        cut_checkpointed(m, n)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use model::arch::place_hybrid::CheckpointHost;
    use runtime::seqstate::Price;

    use super::{counted, planned_pins};

    /// A load whose plan priced no checkpoint is refused by name, as is one that pins a byte more than its plan
    /// counted. Mutant: `None` read as 0 bytes, or as nothing to hold.
    #[test]
    fn a_plan_that_counts_no_checkpoints_is_refused() {
        let none = planned_pins(None, 4_096).expect_err("a plan that counts none");
        assert!(none.to_string().contains("counts no checkpoints"), "{none}");
        let host = CheckpointHost {
            price: Price {
                point_bytes: 1_000,
                every: 16_384,
            },
            past: 81_920,
        };
        let planned = planned_pins(Some(host), 4_096).expect("a priced plan");
        let whole = host.bytes(4_096, NonZeroUsize::MIN).expect("a ledger");
        assert_eq!(planned, whole);
        assert!(planned > 0);
        assert!(counted(planned, planned).is_ok());
        let over = counted(planned + 1, planned).expect_err("a byte more than the plan's");
        assert!(over.to_string().contains("the plan counted"), "{over}");
    }
}
