//! The `glm_loop` program's session: [`Batch`] over the placed body, one sequence, a prompt fed in
//! units of rows ([`bloomery_gpu_glmloop::prefill`]), one unit a walk. The body has no adaptive
//! residency, so an open that asks for one is refused by name.
//!
//! A cut keeps the positions below it while the ring behind each looped layer's rows still holds the
//! window a later step reads; a deeper one goes back to the nearest checkpoint a prompt call took
//! ([`bloomery_gpu_glmloop::rings`]).

use std::num::NonZeroUsize;

use bloomery_gpu::checkpoint::prompt_marked;
use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_glmloop::Body;
use bloomery_gpu_glmloop::prefill::{prefill, prompt};
use bloomery_levers::HostCfg;
use gguf::Split;
use model::arch::glm_loop::place::PlanInputs;
use model::placement::Plan;
use runtime::seqstate::Kept;

use super::{Batch, SingleSequence, cut_checkpointed};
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

    fn open_placed(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        word: Residency,
        _slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        if word != Residency::Off {
            return Err(GpuError::plan(
                WHAT,
                format!("residency {word:?}: this program's experts stay where the plan put them"),
            ));
        }
        Body::open_placed(crate::split_of(file, WHAT)?, plan, inputs, 0, host)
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

    /// One unit a walk, whose rows the plan's reserve holds: no group to make.
    fn group(_m: &mut GpuModel<Body>, _g: usize) -> Result<bool, GpuError> {
        Ok(false)
    }

    /// The ids in units of rows, and the call's checkpoints ([`prompt_marked`]).
    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_marked(m, ids, prompt)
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
