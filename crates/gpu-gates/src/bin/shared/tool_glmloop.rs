//! GLM-5.4's body as the family's command-line tools open it (`generate_glmloop`, `ppl_glmloop`).

use bloomery_gpu::GpuError;
use bloomery_gpu::host::served::prompt_pass;
use bloomery_gpu_glmloop::prefill::prompt;
use bloomery_gpu_glmloop::{Body, GlmLoopModel};
use model::arch::glm_loop::hparams::Hparams;

use crate::hybrid_tool::Tool;

pub struct GlmLoop;

impl Tool for GlmLoop {
    type H = Hparams;
    type Body = Body;

    const ARCH: &'static str = "glm_loop";
    const PLACE: &'static str = "glmloop";

    fn feed(m: &mut GlmLoopModel, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_pass(m, |m| prompt(m, ids))
    }
}
