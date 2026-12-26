//! The `glm_loop` program's session: [`Batch`] over the placed body, one sequence, a prompt fed in
//! units of rows ([`bloomery_gpu_glmloop::prefill`]), a group of them a walk.
//!
//! A cut keeps the positions below it while the ring behind each looped layer's rows still holds the
//! window a later step reads; a deeper one goes back to the nearest checkpoint a prompt call took
//! ([`bloomery_gpu_glmloop::rings`]).

use std::num::NonZeroUsize;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::reseat::Reseated;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_glmloop::prefill::{prefill, prompt_call, set_prefill_group};
use bloomery_gpu_glmloop::{Body, PromptBody};
use bloomery_levers::{BonusPick, HostCfg};
use gguf::Split;
use model::arch::glm_loop::place::{self, PlanInputs};
use model::placement::Plan;
use runtime::seqstate::Kept;

use super::{Batch, HybridCfg, SingleSequence, cut_checkpointed};
use crate::Keep;

const WHAT: &str = "glm_loop session";

/// A GLM-5.4 session.
pub type GlmLoopSession = crate::Session<Body>;

impl Batch for Body {
    type Inputs = PlanInputs;
    type Sequences = SingleSequence;

    const WHAT: &'static str = WHAT;

    fn read(file: &Split) -> Result<PlanInputs, GpuError> {
        PlanInputs::read(file).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The prompt group's units priced into the plan's prompt reserve.
    fn configure(inputs: &mut PlanInputs, cfg: &HybridCfg) -> Result<(), GpuError> {
        place::configure_group(inputs, cfg.group).map_err(|e| GpuError::plan(WHAT, e))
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
        Body::open_placed_with(file, plan, inputs, 0, host, word)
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
