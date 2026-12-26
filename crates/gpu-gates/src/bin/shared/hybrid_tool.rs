//! The session the command-line tools of a placed family open (`generate_glmloop`, `ppl_glmloop`,
//! `generate_ling33`, `ppl_ling33`): one card beside the host, the routed experts where the plan puts them,
//! the plan's lines on stderr before the load, the load's and the capture's on stdout. A tool includes it by
//! `#[path]` beside `shared/gate_card.rs`.

use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Instant;

use app::arch::{Batch, HybridCfg};
use app::{CardWatch, Loaded, OpenArgs, OpenLog, Session, SessionError};
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::TierBody;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::StepMode;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::{GpuError, GpuModel};
use bloomery_gpu_gates::generate::stage_pages;
use bloomery_gpu_gates::{GateError, card_bytes, need, record};
use bloomery_levers::{
    CARD_BUDGET, HOST_LOCK, HOST_POPULATE, KV_FLOOR, KV_HOST, Levers, RESEAT, RESIDENCY,
    ROUTE_RESIDENT_BONUS,
};
use gguf::Split;
use model::arch::kv_quant::KvPair;
use model::arch::place_hybrid::PlanInputs;
use model::placement::{Machine, Plan, PlanLevers, workstation};

/// The levers every tool's open acts on.
pub const OPEN_LEVERS: [&str; 8] = [
    CARD_BUDGET,
    HOST_POPULATE,
    HOST_LOCK,
    KV_FLOOR,
    KV_HOST,
    RESIDENCY,
    RESEAT,
    ROUTE_RESIDENT_BONUS,
];

/// A family's body as its tools open it, and the family's words in their lines.
pub trait Tool: 'static {
    /// The file's hyperparameters.
    type H: 'static;
    type Body: Batch<Inputs = PlanInputs<Self::H>> + TierBody<Experts = HostRun> + 'static;

    /// The architecture the `load` line names.
    const ARCH: &'static str;
    /// The placement's name in the plan's line.
    const PLACE: &'static str;

    /// Feed `ids` in units and return the greedy id after the last.
    fn feed(m: &mut GpuModel<Self::Body>, ids: &[u32]) -> Result<u32, GpuError>;
}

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

struct Log<T> {
    since: Instant,
    plan_only: bool,
    /// The routed experts the plan put on the card.
    card_experts: u64,
    of: PhantomData<T>,
}

impl<T: Tool> OpenLog<T::Body> for Log<T> {
    fn plan(
        &mut self,
        place: &'static str,
        inputs: &PlanInputs<T::H>,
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
        self.card_experts = plan.n_l.iter().sum();
        Ok(!self.plan_only)
    }

    fn load(&mut self, m: &GpuModel<T::Body>) -> Result<(), SessionError> {
        println!(
            "load arch={} resident_bytes={} layers={} card_experts={} load_s={:.1}",
            T::ARCH,
            m.resident_bytes(),
            m.layers().len(),
            self.card_experts,
            self.since.elapsed().as_secs_f64()
        );
        if let Some(pick) = T::Body::route_bonus(m) {
            record::route_bonus(pick).print();
        }
        if let Some(word) = T::Body::reseat_word(m) {
            println!("{word}");
        }
        Ok(())
    }

    fn capture(&mut self, nodes: usize) -> Result<(), SessionError> {
        println!("capture graph_nodes={nodes}");
        Ok(())
    }

    fn card_watch(&mut self) -> Result<Box<dyn CardWatch>, SessionError> {
        card_bytes::watch()
    }
}

/// The session of `path` as `ask` says; `None` when it ends at the plan. The card's experts stay where the
/// plan puts them unless `BLOOMERY_RESIDENCY` names a rule.
pub fn open<T: Tool>(
    path: &Path,
    levers: &Levers,
    ask: &Ask,
) -> Result<Option<Session<T::Body>>, GateError> {
    let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let card = crate::gate_card::room()?;
    let mut place = PlanLevers::from_levers(levers)?;
    if ask.host_only {
        place.card_experts_cap = Some(0);
    }
    let pages = stage_pages(card, &place)?;
    let rule = levers.residency().map(Residency::parse).transpose()?;
    let args = OpenArgs {
        place: T::PLACE,
        machine: |layers| workstation::plan_on(card, layers),
        ctx: ask.ctx,
        mode: ask.mode,
        cfg: HybridCfg {
            place,
            host: levers.host(),
            residency: rule.unwrap_or(Residency::Off),
            group: 1,
            slots: NonZeroUsize::MIN,
            pages,
            draft: false,
            full_kv: ask.kv,
            route: RouteDials::from_levers(levers),
            reseat: levers.reseat(),
        },
    };
    let mut log = Log::<T> {
        since: Instant::now(),
        plan_only: ask.plan_only,
        card_experts: 0,
        of: PhantomData,
    };
    Loaded::<T::Body>::open(split, args, &mut log)?
        .map(|loaded| loaded.ready(&mut log).map_err(GateError::from))
        .transpose()
}
