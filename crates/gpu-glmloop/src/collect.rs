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
use bloomery_gpu::model::StepMode;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::DeviceBuffer;
use model::arch::names;

use crate::body::GlmLoopModel;
use crate::ffn::{N_EXPERT, N_USED};

const WHAT: &str = "glm_loop collect";

/// Attach the collector to `m` for a walk of prompt units or of steps: eager steps, since an entry is
/// allocated at its first feed, and the host tier summing the rows its routed downs read. A unit of `m`
/// rows feeds what `m` steps feed.
///
/// # Errors
/// A load with a routed expert on the card, by name: the step's card leg hands no f32 row of its downs over.
pub fn attach(m: &mut GlmLoopModel) -> Result<&'static Collector, GpuError> {
    let layers = m.layers();
    let (_, _, body) = m.body_parts(WHAT)?;
    let carded: Vec<usize> = layers.filter(|&l| body.card_experts(l)).collect();
    if !carded.is_empty() {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "layers {carded:?} hold routed experts on the card, whose downs' rows the step hands \
                 to no collector: plan a collecting load with none"
            ),
        ));
    }
    let collector = imatrix::attach();
    // A unit's rows are served by the tier's batch, a step's by its host run.
    let downs = Some(collector.host_downs());
    let tier = body.shell.hybrid_mut();
    tier.set_down_tap(downs);
    tier.host_mut().set_down_tap(downs);
    m.set_mode(StepMode::Eager);
    Ok(collector)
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

/// Routed layer `l`'s normed row, which its router, its shared expert and each expert of `picks` read.
pub(crate) fn routed(
    gpu: &Gpu,
    l: usize,
    (normed, picks): (&DeviceBuffer<f32>, &DeviceBuffer<u32>),
    hidden: usize,
) -> Result<(), GpuError> {
    let Some(c) = imatrix::collector() else {
        return Ok(());
    };
    for name in [
        names::ffn_gate_inp(l),
        names::ffn_gate_shexp(l),
        names::ffn_up_shexp(l),
    ] {
        c.feed_dense(gpu, &name, normed, (1, hidden))?;
    }
    let [gate, up, _] = names::routed_stacks(l);
    for name in [gate, up] {
        let dims = (1, N_USED, hidden, N_EXPERT);
        c.feed_routed(gpu, &name, (normed, picks), dims, false)?;
    }
    Ok(())
}

/// Dense layer `l`'s normed row.
pub(crate) fn dense(
    gpu: &Gpu,
    l: usize,
    normed: &DeviceBuffer<f32>,
    hidden: usize,
) -> Result<(), GpuError> {
    let Some(c) = imatrix::collector() else {
        return Ok(());
    };
    for name in [names::ffn_gate(l), names::ffn_up(l)] {
        c.feed_dense(gpu, &name, normed, (1, hidden))?;
    }
    Ok(())
}
