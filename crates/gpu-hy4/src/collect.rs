//! The importance collector ([`bloomery_gpu::imatrix`]) on this body: the load a collecting walk
//! needs ([`attach`]) and the feed of a routed layer's gate and up ([`routed`]).
//!
//! Every dense site feeds its own entry as it projects ([`bloomery_gpu::arch::hybrid::Site`]): the
//! query and key-value projections, the output gate and `attn_output`, the indexer's projections,
//! the engram site's, the latent pair and the three matrices of the shared and the dense blocks. The
//! routed gate and up read the latent rows the step's boundary or a prompt unit holds, one count a
//! pick; the routed downs' rows, formed on the host after the experts' clamp, are summed by its tier
//! ([`bloomery_gpu::imatrix`]'s host side), in a step and in a prompt unit.
//! Not collected: the per-head latent matrices (`attn_k_b`, `attn_v_b`), which stay Q8_0, and the
//! head.

use bloomery_gpu::imatrix::{self, Collector};
use bloomery_gpu::model::StepMode;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use cuda_core::DeviceBuffer;
use model::arch::names::{ffn_gate_exps, ffn_up_exps};

use crate::body::{Body, Ffn, Router};

const WHAT: &str = "hy4 collect";

/// Attach the collector to `m` for a walk of steps or of prompt units: eager steps, an entry for every
/// site at zero, the host tier's union slabs of one column and the down taps of its step and of its
/// batch service on the collector's host side. The entries are allocated here and not at a site's first
/// feed: a step feeds while its stream waits for the host's experts, and an allocation waits for the
/// stream.
///
/// # Errors
/// By name: a load with no host tier, and a routed layer with an expert on the card, whose down's
/// rows the card leg hands to no collector.
pub fn attach(m: &mut GpuModel<Body>) -> Result<&'static Collector, GpuError> {
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let placed = body.placed.as_mut().ok_or(GpuError::State {
        what: WHAT,
        missing: "a placed load (the host tier that sums the routed downs' rows)",
    })?;
    let carded: Vec<usize> = (0..body.layers.len())
        .filter(|&l| placed.side.n_card(l) > 0)
        .collect();
    if !carded.is_empty() {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "layers {carded:?} hold routed experts on the card, whose downs' rows the step \
                 hands to no collector: plan a collecting load with none"
            ),
        ));
    }
    let collector = imatrix::attach();
    let zero = |name: &str, width: usize, experts: usize| {
        let (sums, counts) = (vec![0.0; width * experts], vec![0.0; experts]);
        collector.seed(gpu, name, (width, experts), &sums, &counts)
    };
    for (l, layer) in body.layers.iter().enumerate() {
        for site in layer.sites() {
            zero(site.name(), site.k(), 1)?;
        }
        if let Ffn::Routed { .. } = layer.ffn {
            for name in [ffn_gate_exps(l), ffn_up_exps(l)] {
                zero(&name, body.sh.latent, Router::N_EXPERT)?;
            }
        }
    }
    let tier = &mut placed.shell.hybrid;
    tier.set_down_tap(Some(collector.host_downs()));
    let host = tier.host_mut();
    host.prepare_union(1)?;
    host.set_down_tap(Some(collector.host_downs()));
    m.set_mode(StepMode::Eager);
    Ok(collector)
}

/// Routed layer `l`'s `rows` latent rows, which the gate and the up of each expert of `picks` read.
pub(crate) fn routed(
    gpu: &Gpu,
    l: usize,
    (latent, picks): (&DeviceBuffer<f32>, &DeviceBuffer<u32>),
    (rows, width): (usize, usize),
) -> Result<(), GpuError> {
    let Some(c) = imatrix::collector() else {
        return Ok(());
    };
    for name in [ffn_gate_exps(l), ffn_up_exps(l)] {
        let dims = (rows, Router::N_USED, width, Router::N_EXPERT);
        c.feed_routed(gpu, &name, (latent, picks), dims, false)?;
    }
    Ok(())
}
