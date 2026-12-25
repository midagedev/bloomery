//! The Hy4-flash load the family's command-line tools open (`generate_hy4`, `ppl_hy4`): one card beside
//! the host, the routed experts where the plan puts them, no residency machine, so two runs of one
//! file hold the same experts on the card. The plan's lines go to stderr before the load and the
//! load's to stdout. A tool includes it by `#[path]` beside `shared/gate_card.rs`.

use std::path::Path;
use std::time::Instant;

use bloomery_gpu::GpuModel;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::StepMode;
use bloomery_gpu_gates::hy4_pass;
use bloomery_gpu_gates::{GateError, need, record};
use bloomery_gpu_hy4::Body;
use bloomery_levers::Levers;
use gguf::Split;
use model::arch::hy4::place::PlanInputs;
use model::placement::{PlanLevers, workstation};

/// What a tool asks of the open.
pub struct Ask {
    /// The positions the caches are planned for.
    pub ctx: usize,
    /// No routed expert on the card, whatever room the plan finds there.
    pub host_only: bool,
    /// The placed prompt pass beside the step, at the widest shape the plan holds.
    pub pass: bool,
    /// End at the plan's lines: nothing is loaded.
    pub plan_only: bool,
}

/// The load of `path` as `ask` says; `None` when it ends at the plan.
///
/// # Errors
/// A file the reader or the plan refuses, a pass no shape of which the plan holds, or the load's own.
pub fn open(path: &Path, levers: &Levers, ask: &Ask) -> Result<Option<GpuModel<Body>>, GateError> {
    let since = Instant::now();
    let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let read = PlanInputs::read(&split)?;
    let ctx = u64::try_from(ask.ctx)?;
    read.check_ctx(ctx)?;
    let machine = workstation::plan_on(crate::gate_card::room()?, read.hp.n_layer);
    // The levers as given: no server default of a cache that grows or sits on the host.
    let mut place = PlanLevers::from_levers(levers)?;
    if ask.host_only {
        place.card_experts_cap = Some(0);
    }
    let shape = if ask.pass {
        let fits = |i: &PlanInputs, m: &_| i.plan(m, ctx, &place).map(|_| ());
        let picked =
            hy4_pass::pick(&read, ask.ctx, &machine, &fits)?.map_err(|no| no.to_string())?;
        if let Some(why) = picked.given_up {
            eprintln!("{why}");
        }
        Some(picked.shape)
    } else {
        None
    };
    let inputs = match shape {
        Some(s) => hy4_pass::inputs_for(&read, ask.ctx, s)?,
        None => read,
    };
    let plan = inputs.plan(&machine, ctx, &place)?;
    record::plan("hy4", &machine, &plan).eprint();
    need::print(&plan, 0, 0, true)?;
    eprintln!(
        "plan card_experts_per_layer={:?} host_experts={} host_expert_bytes={} \
         nvme_expert_bytes={} pass={}",
        plan.n_l,
        plan.host.experts,
        plan.host.expert_bytes,
        plan.host.nvme_expert_bytes,
        shape.map_or("none".to_string(), hy4_pass::shape_name),
    );
    if ask.plan_only {
        return Ok(None);
    }
    let mut m = Body::open_placed_with(
        split,
        (&plan, &inputs),
        0,
        levers.host(),
        (shape, Residency::Off),
    )?;
    m.set_mode(StepMode::Graph);
    println!(
        "load arch=hy_v4_flash model={} resident_bytes={} ctx={} load_s={:.1}",
        path.display(),
        m.resident_bytes(),
        ask.ctx,
        since.elapsed().as_secs_f64()
    );
    Ok(Some(m))
}
