//! The importance collector on the Ergo body: what a collecting walk over steps needs besides the
//! step's own feed ([`crate::step`] hands the collector the up stacks' normed row and the router's
//! picks), the routed downs' input rows and the walk's mode.
//!
//! The relu² card leg quantizes the activations the down reads and keeps no f32 row of them, so a
//! collecting load holds no routed expert on the card (a load's floor card budget, as the
//! gate's `zero` arm): every pick runs on the host tier, whose union forms each expert's rows as f32
//! and sums their squares into the collector's host side ([`HostRun::set_down_tap`]: a step's one
//! column served as a union of one, the same sums bit for bit). The steps run eager: the collector's
//! entries allocate on the first feed, which a captured graph cannot.

use bloomery_gpu::GpuError;
use bloomery_gpu::imatrix::{self, Collector};
use bloomery_gpu::model::StepMode;

use crate::body::{ErgoModel, WHAT, shape};

/// Attach the collector to `m` for a collecting walk of steps: eager steps, the host tier's union
/// slabs of one column and its down tap set to the collector's host side. Refused by name when a
/// routed layer holds an expert on the card (its down rows are never f32 there). Once per load.
pub fn attach(m: &mut ErgoModel) -> Result<&'static Collector, GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    let on_card: Vec<(usize, usize)> = body
        .card_experts()
        .into_iter()
        .enumerate()
        .filter(|&(_, n)| n > 0)
        .collect();
    if !on_card.is_empty() {
        return Err(shape(format!(
            "a collecting load holds no routed expert on the card (the card leg keeps no f32 row of \
             the rows its down reads); layers holding some: {on_card:?}"
        )));
    }
    let collector = imatrix::attach();
    let host = body.hybrid_mut().host_mut();
    host.prepare_union(1)?;
    host.set_down_tap(Some(collector.host_downs()));
    m.set_mode(StepMode::Eager);
    Ok(collector)
}
