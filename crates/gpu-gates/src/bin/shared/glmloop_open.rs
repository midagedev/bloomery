//! The GLM-5.4 session the family's command-line tools open (`generate_glmloop`, `ppl_glmloop`): one card
//! beside the host, the routed experts where the plan puts them, the plan's lines on stderr before the
//! load and the load's on stdout. A tool includes it by `#[path]` beside `shared/gate_card.rs`.

use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Instant;

use app::arch::HybridCfg;
use app::arch::glmloop::GlmLoopSession;
use app::{CardWatch, Loaded, OpenArgs, OpenLog, SessionError};
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::StepMode;
use bloomery_gpu_gates::generate::stage_pages;
use bloomery_gpu_gates::{GateError, card_bytes, need, record};
use bloomery_gpu_glmloop::{Body, GlmLoopModel};
use bloomery_levers::Levers;
use gguf::Split;
use model::arch::glm_loop::place::PlanInputs;
use model::arch::kv_quant::KvPair;
use model::placement::{Machine, Plan, PlanLevers, workstation};

/// What a tool asks of the open.
pub struct Ask {
    /// The positions the caches are planned for.
    pub ctx: usize,
    pub mode: StepMode,
    /// No routed expert on the card, whatever room the plan finds there.
    pub host_only: bool,
    /// End at the plan's lines: nothing is loaded.
    pub plan_only: bool,
    /// The form the cached latents are stored in.
    pub kv: KvPair,
}

/// The value of a tool's `--cache-type-k`, `f16` for none.
pub fn cache_type(word: Option<&str>) -> Result<KvPair, GateError> {
    KvPair::from_flags(word, None).map_err(GateError::from)
}

struct Log {
    since: Instant,
    plan_only: bool,
}

impl OpenLog<Body> for Log {
    fn plan(
        &mut self,
        place: &'static str,
        inputs: &PlanInputs,
        machine: &Machine,
        plan: &Plan<'_>,
    ) -> Result<bool, SessionError> {
        record::plan(place, machine, plan).eprint();
        need::print(plan, 0, 0, true).map_err(|e| SessionError::Refused(e.to_string()))?;
        eprintln!(
            "plan card_experts_per_layer={:?} host_experts={} host_expert_bytes={} \
             nvme_expert_bytes={} host_room={} ({}) prompt_reserve={}",
            plan.n_l,
            plan.host.experts,
            plan.host.expert_bytes,
            plan.host.nvme_expert_bytes,
            inputs.room.0,
            inputs.room.1,
            inputs.prompt_reserve,
        );
        Ok(!self.plan_only)
    }

    fn load(&mut self, m: &GlmLoopModel) -> Result<(), SessionError> {
        println!(
            "load arch=glm_loop resident_bytes={} layers={} load_s={:.1}",
            m.resident_bytes(),
            m.layers().len(),
            self.since.elapsed().as_secs_f64()
        );
        Ok(())
    }

    fn capture(&mut self, nodes: usize) -> Result<(), SessionError> {
        println!("capture nodes={nodes}");
        Ok(())
    }

    fn card_watch(&mut self) -> Result<Box<dyn CardWatch>, SessionError> {
        card_bytes::watch()
    }
}

/// The session of `path` as `ask` says; `None` when it ends at the plan.
pub fn open(path: &Path, levers: &Levers, ask: &Ask) -> Result<Option<GlmLoopSession>, GateError> {
    let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let card = crate::gate_card::room()?;
    let mut place = PlanLevers::from_levers(levers)?;
    if ask.host_only {
        place.card_experts_cap = Some(0);
    }
    let pages = stage_pages(card, &place)?;
    let args = OpenArgs {
        place: "glmloop",
        machine: |layers| workstation::plan_on(card, layers),
        ctx: ask.ctx,
        mode: ask.mode,
        cfg: HybridCfg {
            place,
            host: levers.host(),
            residency: Residency::Off,
            group: 1,
            slots: NonZeroUsize::MIN,
            pages,
            draft: false,
            full_kv: ask.kv,
        },
    };
    let mut log = Log {
        since: Instant::now(),
        plan_only: ask.plan_only,
    };
    Loaded::<Body>::open(split, args, &mut log)?
        .map(|loaded| loaded.ready(&mut log).map_err(GateError::from))
        .transpose()
}
