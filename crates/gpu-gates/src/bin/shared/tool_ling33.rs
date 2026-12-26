//! Ling 3.3 Flash's body as the family's command-line tools open it (`generate_ling33`, `ppl_ling33`). The
//! router is compiled for its expert count, so the body is picked by the file's ([`routes_as_the_cut`]).

use std::marker::PhantomData;

use bloomery_gpu::host::served::prompt_pass;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::{GpuError, GpuModel};
use bloomery_gpu_ling33::Body;
use bloomery_gpu_ling33::prefill::prompt;
use model::arch::ling33::hparams::Hparams;

use crate::hybrid_tool::Tool;

#[path = "ling33_router.rs"]
mod router;
pub use router::routes_as_the_cut;

/// The body under the router `R`.
pub struct Ling<R>(PhantomData<R>);

impl<R: RouterEntry + 'static> Tool for Ling<R> {
    type H = Hparams;
    type Body = Body<R>;

    const ARCH: &'static str = "ling33";
    const PLACE: &'static str = "ling33";

    fn feed(m: &mut GpuModel<Body<R>>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_pass(m, |m| prompt(m, ids))
    }
}
