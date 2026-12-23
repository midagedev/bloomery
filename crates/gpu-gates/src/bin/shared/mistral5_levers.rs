//! A Mistral 5 placed load's residency machine and prompt stream as its plan resolves them: the one composition
//! `generate_mistral5` opens by and the real gate's `admit` arm judges. The levers' unset rule is the body's
//! (`bloomery_gpu_mistral5::body::placed::{residency_at, xstream_word}`: the serving word and `admit` on a load with
//! passes); the plan then keeps, moves or turns the serving word `off` by the pair rule
//! (`bloomery_gpu_gates::residency::at_plan`: no host expert to move, no room on the card, no churn pool the host holds).

use bloomery_gpu::GpuModel;
use bloomery_gpu::folder::Model;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::xstream::{XMode, XStreamBody};
use bloomery_gpu_gates::GateError;
use bloomery_gpu_mistral5::body::Body;
use bloomery_gpu_mistral5::body::placed::{RESIDENCY_SERVING, residency_at, xstream_word};
use bloomery_levers::{HostCfg, ResidencyPick, ResidencyWhy, UnhostedPool};
use model::arch::mistral5::place::PlanInputs;
use model::placement::Plan;

/// What a placed load runs: the machine's word and why, and the prompt stream's word.
#[derive(Clone, Copy, Debug)]
pub struct Picked {
    pub residency: ResidencyPick,
    pub xstream: &'static str,
}

impl Picked {
    /// The load line's words: `xstream=<word> residency=<word> (<why>)`.
    pub fn line(&self) -> String {
        format!(
            "xstream={} residency={} ({})",
            self.xstream,
            self.residency.word,
            self.residency.why.name()
        )
    }
}

/// The two levers as `set` (`BLOOMERY_RESIDENCY`, `BLOOMERY_XSTREAM`; `None` unset) for a placed load of `plan` with
/// passes of `rows` rows; `fixed` beside a check that compares two walks bit for bit ([`residency_at`]). A set word is
/// the set word; the stream's word follows the machine's ([`xstream_word`]).
pub fn pick(
    (residency, xstream): (Option<&'static str>, Option<&'static str>),
    plan: &Plan<'_>,
    rows: usize,
    fixed: bool,
) -> Result<Picked, GateError> {
    let asked = match residency {
        Some(word) => ResidencyPick {
            word,
            why: ResidencyWhy::Set,
        },
        None => {
            bloomery_levers::residency_unset(residency_at(rows, fixed)).serving(RESIDENCY_SERVING)
        }
    };
    let residency =
        bloomery_gpu_gates::residency::at_plan(UnhostedPool::NotCarried, plan, 0, asked)?;
    let machine = Residency::parse(residency.word)?;
    Ok(Picked {
        residency,
        xstream: xstream_word(xstream, machine, rows),
    })
}

/// `load` placed by `plan` ([`Body::open_placed_with`]) at `ctx` positions and passes of `rows` rows under `picked`:
/// the host set read in under a machine (the machine's host experts are served from it), the prompt stream set where
/// it is not `off`, the bulk prompt armed by `bulk` (`BLOOMERY_BULK_PROMPT` as set;
/// [`Body::arm_bulk`]).
pub fn open(
    load: Model,
    (plan, inputs): (&Plan<'_>, &PlanInputs),
    host: HostCfg,
    (ctx, rows): (usize, usize),
    picked: &Picked,
    bulk: Option<bool>,
) -> Result<GpuModel<Body>, GateError> {
    const WHAT: &str = "mistral5_levers::open";
    let residency = Residency::parse(picked.residency.word)?;
    let host = HostCfg {
        populate: host.populate || residency != Residency::Off,
        ..host
    };
    let mut m = Body::open_placed_with(load, (plan, inputs), 0, host, (ctx, rows, residency))?;
    let mode = XMode::parse(picked.xstream)?;
    if mode != XMode::Off {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.set_xstream(gpu, mode)?;
    }
    let (gpu, w, body) = m.body_parts(WHAT)?;
    println!("{}", body.arm_bulk(gpu, w, bulk)?);
    Ok(m)
}
