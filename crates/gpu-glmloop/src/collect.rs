//! The importance collector ([`bloomery_gpu::imatrix`]) on this body: the rows each weight's input is
//! handed over by, a feed a launch of the step, and the load a collecting walk needs ([`attach`]).
//!
//! A looped layer's two visits run the same weights, so both feed the same entries: a dense weight
//! there counts two rows a token, a routed stack sixteen picks. The indexer's weights run on a layer's
//! first visit only and count one row a token.
//!
//! Collected: the attention's projections and the indexer's, the router, the routed stacks, and the gate
//! and up of the shared and the dense blocks. Not collected, as no f32 row of their input is held: the
//! down of the shared and the dense blocks. The per-head latent matrices (`attn_k_b`, `attn_v_b`) are
//! kept at Q8_0, which no matrix steers, and the loop's gates are f32.

use bloomery_gpu::arch::hybrid::Site;
use bloomery_gpu::imatrix::{self, Collector};
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::routed_collect;
use cuda_core::DeviceBuffer;

use crate::body::{Body, GlmLoopModel};

/// Attach the collector to `m` ([`routed_collect::attach`]).
///
/// # Errors
/// A load with a routed expert on the card, by name.
pub fn attach(m: &mut GlmLoopModel) -> Result<&'static Collector, GpuError> {
    routed_collect::attach(m, "glm_loop collect", Body::card_experts)
}

/// The `m` rows `x` a site reads through an activation its caller quantized, or through a batch's wide
/// forms; [`Site::project`] feeds its own.
pub(crate) fn site(
    gpu: &Gpu,
    site: &Site,
    x: &DeviceBuffer<f32>,
    m: usize,
) -> Result<(), GpuError> {
    match imatrix::collector() {
        Some(c) => c.feed_dense(gpu, site.name(), x, (m, site.k())),
        None => Ok(()),
    }
}
