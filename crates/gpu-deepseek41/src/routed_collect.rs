//! The importance collector ([`bloomery_gpu::imatrix`]) on a body over the common routed block: the rows
//! the block's weights read in a step, a feed a launch, and the load a collecting walk needs ([`attach`]).
//! A prompt unit's rows are the walk's own to feed.
//!
//! Not collected, as no f32 row of their input is held: the down of the shared and the dense blocks.

use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::TierBody;
use bloomery_gpu::imatrix::{self, Collector};
use bloomery_gpu::model::{ChainBody, StepMode};
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use cuda_core::DeviceBuffer;
use model::arch::names;

/// Attach the collector to `m` for a walk of prompt units or of steps: eager steps, since an entry is
/// allocated at its first feed, and the host tier summing the rows its routed downs read. A unit of `m`
/// rows feeds what `m` steps feed.
///
/// # Errors
/// A load with a routed expert on the card (`card` names the layers of one), by name `what`: the step's
/// card leg hands no f32 row of its downs over.
pub fn attach<B: ChainBody + TierBody<Experts = HostRun>>(
    m: &mut GpuModel<B>,
    what: &'static str,
    card: fn(&B, usize) -> bool,
) -> Result<&'static Collector, GpuError> {
    let layers = m.layers();
    let (_, _, body) = m.body_parts(what)?;
    let carded: Vec<usize> = layers.filter(|&l| card(body, l)).collect();
    if !carded.is_empty() {
        return Err(GpuError::shape(
            what,
            format!(
                "layers {carded:?} hold routed experts on the card, whose downs' rows the step hands \
                 to no collector: plan a collecting load with none"
            ),
        ));
    }
    let collector = imatrix::attach();
    // A unit's rows are served by the tier's batch, a step's by its host run.
    let downs = Some(collector.host_downs());
    let tier = body.hybrid_mut();
    tier.set_down_tap(downs);
    tier.host_mut().set_down_tap(downs);
    m.set_mode(StepMode::Eager);
    Ok(collector)
}

/// Routed layer `l`'s normed row of `hidden` values, which its router, its shared expert and each expert
/// of `picks` read: `used` of the layer's `experts`.
pub fn routed(
    gpu: &Gpu,
    l: usize,
    (normed, picks): (&DeviceBuffer<f32>, &DeviceBuffer<u32>),
    (hidden, used, experts): (usize, usize, usize),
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
        let dims = (1, used, hidden, experts);
        c.feed_routed(gpu, &name, (normed, picks), dims, false)?;
    }
    Ok(())
}

/// Dense layer `l`'s normed row.
pub fn dense(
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
