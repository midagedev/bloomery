//! The routed block's constants: the common block ([`shared_routed`]) under the renormalized
//! sigmoid router, its top 8 of 256 experts.

use bloomery_gpu::card_experts::CardFamily;
use bloomery_gpu::route_body::sigmoid_256_8;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu_deepseek41::shared_routed;
use model::arch::names;
use model::placement::accepts::Program;

/// The router: the selection by the biased sigmoid scores, the kept unbiased scores over their sum
/// times the file's scale.
pub(crate) type Router = sigmoid_256_8::RouterKernels;

/// The experts a layer routes over, and the experts a token routes to.
pub(crate) const N_EXPERT: usize = <Router as RouterEntry>::N_EXPERT;
pub(crate) const N_USED: usize = <Router as RouterEntry>::N_USED;

/// The card experts' family: the common stack names under the router's counts.
pub(crate) const CARD: CardFamily = CardFamily {
    what: "glm_loop CardExperts",
    program: Program::GlmLoopBody,
    n_expert: N_EXPERT,
    n_used: N_USED,
    stacks: names::routed_stacks,
};

/// The trunk's dense and routed blocks.
pub(crate) type Routed = shared_routed::Routed<Router>;
