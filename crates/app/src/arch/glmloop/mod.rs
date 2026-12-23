//! The `glm_loop` program's session: [`Batch`] over the placed body, one sequence, a prompt fed as
//! its steps. The body has no prompt batch and no adaptive residency, so a session asks it for
//! neither: the one is refused by name where the trait takes it, the other at the open.

use std::num::NonZeroUsize;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_glmloop::Body;
use bloomery_levers::HostCfg;
use gguf::Split;
use model::arch::glm_loop::place::PlanInputs;
use model::placement::Plan;

use super::{Batch, SingleSequence};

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
        residency: Residency,
        _slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        if residency != Residency::Off {
            return Err(GpuError::plan(
                WHAT,
                format!(
                    "residency {residency:?}: this program's experts stay where the plan put them"
                ),
            ));
        }
        Body::open_placed(crate::split_of(file, WHAT)?, plan, inputs, 0, host)
    }

    fn batch(
        _gpu: &Gpu,
        _w: &Weights,
        _body: &mut Body,
        _head: &mut Head,
        _ids: &[u32],
        _at: u32,
    ) -> Result<bool, GpuError> {
        Err(GpuError::State {
            what: WHAT,
            missing: "a prompt batch (this program feeds a prompt as its steps)",
        })
    }

    fn group(_m: &mut GpuModel<Body>, _g: usize) -> Result<bool, GpuError> {
        Ok(false)
    }

    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        m.step(ids)
    }

    fn keepable(m: &GpuModel<Body>, n: u32) -> u32 {
        m.body(WHAT).map_or(0, |b| b.keepable(m.pos(), n))
    }

    fn cut(m: &mut GpuModel<Body>, n: u32) -> Result<(), GpuError> {
        if n == 0 {
            return m.reset();
        }
        m.rollback(n)
    }
}
