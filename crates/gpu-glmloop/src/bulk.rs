//! GLM-5.4's long prompts with whole layers of experts streamed ([`bloomery_gpu::host::bulk_layers`]):
//! the family's stacks and sizes for the common walk's long calls.

use std::collections::BTreeMap;

use bloomery_gpu::host::bulk::{BulkCfg, LoanLayer, LoanStep};
use bloomery_gpu::host::bulk_layers::{BulkLayers, LayersCfg, Lending, Seats};
use bloomery_gpu::host::xstream::XMode;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use model::arch::glm_loop::place::PlanInputs;
use model::arch::glm_loop::stream::{BULK_STAGE_GROUP, BULK_STAGE_GROUPS};
use model::arch::names;
use model::arch::place_hybrid::RingForms;
use model::placement::{Plan, per_expert};

use bloomery_gpu_deepseek41::prompt_walk::BulkTook;

use crate::body::Body;
use crate::ffn::N_EXPERT;
use crate::prefill::T_MAX;

/// The units a prompt walk runs where the bulk prompt may: 4,096 ids, whose card work is just under
/// the copies' time over the link.
pub const WALK_UNITS: usize = 8;

/// What a walk that streams whole layers takes, in ms, whatever its ids up to [`WALK_UNITS`] units; this
/// and the other paths' costs in [`bulk_least`] are one sitting's, on an RTX 5090
/// (`docs/cards/glm54-bulk-cross.card`).
const WHOLE_LAYERS_MS: usize = 13_960;

/// The fewest ids of a walk that streams whole layers: where the lines cross of what it takes and of what
/// the units' own pass takes under `stream`, a first unit and each one more.
#[must_use]
pub const fn bulk_least(stream: XMode) -> usize {
    let (first, more) = match stream {
        XMode::Off | XMode::Admit => (11_725, 9_280),
        XMode::Split => (7_040, 4_690),
    };
    T_MAX + (WHOLE_LAYERS_MS - first) * T_MAX / more
}
// The counts the lever's text names (`bloomery_levers::BULK_PROMPT`).
const _: () = assert!(bulk_least(XMode::Off) == 635 && bulk_least(XMode::Split) == 1_267);

/// The segments a call borrows: the layer the card reads and the one the lane fills.
const SEGMENTS: usize = 2;

/// A card page where the plan read none.
const PAGE: u64 = 2 << 20;

const WHAT: &str = "glm_loop bulk prompt";

/// Why a load whose layers' stacks no one pass reads ([`RingForms::shared`]) streams none of them whole.
const UNLIKE: &str = "the card's expert stacks are read in different forms";

/// Where the copies land and from how many ids a walk streams them, by what else would run it.
#[derive(Clone, Copy, Debug)]
pub struct BulkArm {
    pub seats: Seats,
    pub least: fn(XMode) -> usize,
    pub lane: BulkCfg,
}

impl Default for BulkArm {
    fn default() -> BulkArm {
        BulkArm {
            seats: Seats::Lent,
            least: bulk_least,
            lane: BulkCfg {
                group: BULK_STAGE_GROUP,
                groups: BULK_STAGE_GROUPS,
                ..BulkCfg::default()
            },
        }
    }
}

/// Why a load that runs `plan` streams no whole layers, for what [`Body::arm_bulk`] would refuse of its
/// card's experts and its host's; `None` where it can.
///
/// # Errors
/// By name: a routed stack that is not one of the file's experts.
pub fn plan_short(plan: &Plan<'_>, inputs: &PlanInputs) -> Result<Option<String>, GpuError> {
    if plan.nvme_bytes > 0 {
        return Ok(Some("experts paged on the drive".to_owned()));
    }
    let (mut layers, mut types) = (Vec::new(), Vec::new());
    for (l, &held) in plan.n_l.iter().enumerate() {
        let names = names::routed_stacks(l);
        let stacks: Vec<_> = names
            .iter()
            .filter_map(|name| inputs.model.tensors.iter().find(|t| &t.name == name))
            .collect();
        let [gate, up, down] = stacks[..] else {
            continue;
        };
        let parts = stacks
            .iter()
            .map(|t| per_expert(t, N_EXPERT as u64).map(|(_, bytes)| bytes as usize))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| GpuError::plan(WHAT, e))?;
        if held > 0 {
            layers.push((parts, held as usize));
            types.push([gate.ty, up.ty, down.ty]);
        }
    }
    if !types.is_empty() && RingForms::shared(&types).is_none() {
        return Ok(Some(UNLIKE.to_owned()));
    }
    let layers: Vec<_> = layers.iter().map(|(p, n)| (&p[..], *n)).collect();
    let page = inputs.room_page.unwrap_or(PAGE) as usize;
    Ok(Lending::of((SEGMENTS, N_EXPERT), page, &layers).short())
}

impl Body {
    /// Whether long prompts stream whole layers of experts from here on, as `set` asks
    /// (`BLOOMERY_BULK_PROMPT`): unset, they do where the load can. The load line's words, with why.
    ///
    /// # Errors
    /// By name: `on` where the load cannot. Unset there, or where making the buffers fails (the line
    /// names it), every prompt runs on the common stream.
    pub fn arm_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        set: Option<bool>,
    ) -> Result<String, GpuError> {
        if set == Some(false) {
            return Ok("bulk_prompt=off (set)".to_owned());
        }
        let made = match self.fit_bulk(gpu, w, BulkArm::default()) {
            Err(e) if set.is_none() => Err(e.to_string()),
            made => made?,
        };
        match made {
            Ok(words) => {
                let why = if set.is_some() { "set" } else { "default" };
                Ok(format!("bulk_prompt=on ({why}) {words}"))
            }
            Err(why) if set.is_some() => Err(GpuError::shape(
                WHAT,
                format!("BLOOMERY_BULK_PROMPT=on: {why}"),
            )),
            Err(why) => Ok(format!("bulk_prompt=off ({why})")),
        }
    }

    /// The fewest ids of a walk that streams whole layers under the stream mode that stands; `None` where
    /// none is armed.
    #[must_use]
    pub fn bulk_least(&self) -> Option<usize> {
        self.units.bulk_least()
    }

    /// Why the last long prompt streamed no whole layers though they are armed ([`BatchBufs::bulk_went`]):
    /// read once.
    ///
    /// [`BatchBufs::bulk_went`]: bloomery_gpu_deepseek41::prompt_walk::BatchBufs::bulk_went
    pub fn bulk_went(&mut self) -> Option<String> {
        self.units.bulk_went()
    }

    /// A gate's FAIL-first: the loan's next `step` fails at its lender `at` ([`BulkLayers::fail_next`]).
    /// Whether the load has a loan.
    pub fn fail_next_loan(&mut self, step: LoanStep, at: usize) -> bool {
        let bulk = self.units.bulk_mut();
        bulk.is_some_and(|b| b.fail_next(step, at))
    }

    /// What the bulk walks since the last reading took; `None` where none is armed.
    pub fn take_bulk(&mut self) -> Option<BulkTook> {
        self.units.take_bulk()
    }

    /// A gate's read of the card's experts ([`BulkLayers::card_digests`]). Refused by name: a load with
    /// no bulk prompt armed.
    pub fn card_digests(&mut self, gpu: &Gpu) -> Result<BTreeMap<(usize, u32), u64>, GpuError> {
        let missing = |missing| GpuError::State {
            what: "glm_loop card digests",
            missing,
        };
        let machine = self.shell.hybrid().swap();
        let machine = machine.ok_or(missing("a residency machine"))?;
        let bulk = self.units.bulk_mut().ok_or(missing("a bulk prompt"))?;
        bulk.card_digests(machine, gpu.stream())
    }

    /// A gate's call whose second visit is of a layer that routes to no expert: its refusal, which comes
    /// with the slots lent and the first visit's copies on their way, and with no call to close.
    ///
    /// # Errors
    /// By name: a load with no bulk prompt armed, and a call that was not refused.
    pub fn refused_bulk_call(&mut self, gpu: &Gpu) -> Result<GpuError, GpuError> {
        let missing = |missing| GpuError::State {
            what: "glm_loop refused bulk call",
            missing,
        };
        let hybrid = self.shell.hybrid();
        let machine = hybrid.swap().ok_or(missing("a residency machine"))?;
        let layer = |routed| (0..self.kinds.len()).find(|&l| self.ffn.card_has(l) == routed);
        let visits = [layer(true), layer(false)].into_iter().flatten().collect();
        let bulk = self.units.bulk_mut().ok_or(missing("a bulk prompt"))?;
        let ffn = &self.ffn;
        let call = bulk.open(machine, hybrid.slots(), gpu.stream(), visits, |l| {
            ffn.n_card(l)
        });
        call.err()
            .ok_or(missing("a refusal of a layer with no experts"))
    }

    /// [`Body::arm_bulk`]'s `on`, at `arm`.
    ///
    /// # Errors
    /// By name, where the load cannot.
    pub fn arm_bulk_at(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        arm: BulkArm,
    ) -> Result<String, GpuError> {
        self.fit_bulk(gpu, w, arm)?
            .map_err(|why| GpuError::shape(WHAT, why))
    }

    /// The bulk prompt's buffers made at `arm`: what they are, or why the load cannot.
    fn fit_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        arm: BulkArm,
    ) -> Result<Result<String, String>, GpuError> {
        let Some(source) = self.shell.glue.source_shared() else {
            return Ok(Err("no residency machine to borrow slots from".to_owned()));
        };
        if self.ffn.ring_forms().is_none() {
            return Ok(Err(UNLIKE.to_owned()));
        }
        // Its pass's buffers and staging are in the reserves of a group of more (`place::configure_group`).
        if self.units.group() < 2 {
            return Ok(Err("a walk of one unit".to_owned()));
        }
        let lenders: Vec<LoanLayer> = (0..self.kinds.len())
            .filter(|&l| self.ffn.card_has(l))
            .map(|l| LoanLayer {
                layer: l,
                stacks: names::routed_stacks(l).to_vec(),
            })
            .collect();
        let cfg = LayersCfg {
            seats: arm.seats,
            experts: N_EXPERT,
            layers: self.kinds.len(),
            segments: SEGMENTS,
            lane: arm.lane,
        };
        let layers = match BulkLayers::new(gpu, w, source, &lenders, cfg)? {
            Ok(layers) => layers,
            Err(why) => return Ok(Err(why)),
        };
        self.ffn.arm_ring(gpu, N_EXPERT)?;
        let need = layers.need();
        self.units.set_bulk(layers, arm.least);
        Ok(Ok(format!("lent_bytes={need}")))
    }
}
