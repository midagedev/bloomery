//! The routed block's constants: the common block ([`shared_routed`]) under the grouped sigmoid router,
//! its top 8 of the experts of the best 4 of 8 groups. The released file routes over 512 experts and the
//! gates' cut over 64, each a router of its own, so the body is generic over it ([`crate::Body`]).

use bloomery_gpu::card_experts::CardFamily;
use bloomery_gpu::route_body::{sigmoid_grouped_64_8, sigmoid_grouped_512_8};
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu_deepseek41::shared_routed;
use model::arch::names;
use model::placement::accepts::Program;

/// The released file's router.
pub type Released = sigmoid_grouped_512_8::RouterKernels;
/// The cut's.
pub type Cut = sigmoid_grouped_64_8::RouterKernels;

/// The card experts' family: the common stack names under the router's counts.
pub(crate) const fn card<R: RouterEntry>() -> CardFamily {
    CardFamily {
        what: "ling33 CardExperts",
        program: Program::Ling33Body,
        n_expert: R::N_EXPERT,
        n_used: R::N_USED,
        stacks: names::routed_stacks,
    }
}

/// The trunk's dense and routed blocks.
pub(crate) type Routed<R> = shared_routed::Routed<R>;
