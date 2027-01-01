//! The [`HostServed`](crate::model::HostServed) every hybrid body shares: a
//! body implements [`TierBody`] — its host tier, its residency machine's
//! parts handed over as one value, and its own step around the tier's
//! service — and the blanket impl below holds the forwards the bodies wrote
//! by hand, once. A body that runs no residency machine returns `None` from
//! [`TierBody::residency_parts`] and the machine's calls keep
//! [`HostServed`]'s defaults.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cuda_core::CudaStream;
use runtime::swaprule::{KeptRows, SwapRule};

use crate::Gpu;
use crate::GpuError;
use crate::fault::read_cards;
use crate::host::HostExperts;
use crate::host::PassKind;
use crate::host::swap::{BoundaryAt, ResetReport, Residency};
use crate::host::swap_source::ResidencyGlue;
use crate::hybrid::{Chain, HostResidency, Hybrid, Refusal};
use crate::model::{ChainBody, GpuModel, HostServed, Rollback};
use crate::tensor::DeviceTensor;

/// A body whose host tier is a [`Hybrid`]: what the shared [`HostServed`]
/// impl needs of it — the tier, the residency machine's parts, and the body's
/// own step around the tier's service, which stays in the body.
pub trait TierBody {
    /// The tier's host experts: the architecture's host run.
    type Experts: HostExperts;

    /// The body's host tier.
    #[must_use]
    fn hybrid(&self) -> &Hybrid<Self::Experts>;

    /// The body's host tier when this load has one. A body whose plan can seat every expert on
    /// the card holds no tier then and answers `None`; a reader that serves either load (the
    /// serve seat's censuses) goes through here, and [`TierBody::hybrid`] stays for a caller that
    /// demands the tier. The default is the tier itself.
    #[must_use]
    fn host_tier(&self) -> Option<&Hybrid<Self::Experts>> {
        Some(self.hybrid())
    }

    /// The body's host tier, mutable.
    fn hybrid_mut(&mut self) -> &mut Hybrid<Self::Experts>;

    /// Called before the residency machine moves slots and before the pass that reads them (a
    /// boundary, a reset): a body that lent slots to a prompt call has them filled again here
    /// ([`crate::host::bulk::BulkHost::settle`]). The default lent none.
    fn residency_ready(&mut self) -> Result<(), GpuError> {
        Ok(())
    }

    /// Called after the residency machine moved slots (a boundary's flips, a reset, a reseed):
    /// a body whose readers keep a copy of the slot map's live counts reads them again. The
    /// default keeps none.
    fn residency_moved(&self) -> Result<(), GpuError> {
        Ok(())
    }

    /// The body's residency machine's parts — the glue, the tier, the slot
    /// map's card copy — as one value of disjoint borrows; `None` for a body
    /// that runs no machine.
    #[must_use]
    fn residency_parts(&mut self) -> Option<ResidencyParts<'_, Self::Experts>>;

    /// The body's own step around the tier's service of the chain `chain` a
    /// graph replay just submitted ([`HostServed::serve_captured`]'s body):
    /// the architecture's part of the step, before or around
    /// [`Hybrid::serve_captured_of`], stays here.
    fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError>;
}

/// The parts [`TierBody::residency_parts`] hands the shared impl: disjoint
/// borrows of the body, so the machine's calls go through them together.
pub struct ResidencyParts<'a, E: HostExperts> {
    /// The machine's glue, which drives and logs it.
    pub glue: &'a mut ResidencyGlue,
    /// The host tier the machine runs over.
    pub hybrid: &'a mut Hybrid<E>,
    /// The slot map's card copy, a second reference of the body's.
    pub slots: &'a Arc<DeviceTensor<u32>>,
}

impl<B: TierBody> HostServed for B {
    /// The body's own step around the tier's service
    /// ([`TierBody::serve_chain`]).
    fn serve_captured(&mut self, chain: Chain) -> Result<(), GpuError> {
        self.serve_chain(chain)
    }

    /// Whether the tier has a service in a replay of `chain` ([`Hybrid::serves`]).
    fn serves(&self, chain: Chain) -> bool {
        self.host_tier().is_some_and(|t| t.serves(chain))
    }

    /// The tier's word of a failed launch ([`Hybrid::watch_launch`]).
    fn watch_launch(&mut self, failed: &Arc<AtomicBool>) {
        if self.host_tier().is_some() {
            self.hybrid_mut().watch_launch(failed);
        }
    }

    /// The tier's note on `e` ([`Hybrid::noted`]).
    fn noted(&self, e: GpuError) -> GpuError {
        self.hybrid().noted(e)
    }

    /// The tier's refusal that failed the step's service, once
    /// ([`Hybrid::take_step_refusal`]).
    fn take_host_refusal(&mut self) -> Option<Refusal> {
        self.hybrid_mut().take_step_refusal()
    }

    /// The tier's refusal poison lifted ([`Hybrid::lift_refusal`]) — the
    /// settling a reset runs is [`Hybrid::settle`]'s, the body's reset.
    fn lift_refusal(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        self.hybrid_mut().lift_refusal(stream)
    }

    /// The refusal the tier is poisoned by now ([`Hybrid::refusal_poison`]).
    fn refusal_poison(&self) -> Option<Refusal> {
        self.hybrid().refusal_poison()
    }

    /// The host set the placed load read in and locked, which the tier holds
    /// ([`Hybrid::residency`]).
    fn host_residency(&self) -> Option<&HostResidency> {
        self.hybrid().residency()
    }

    /// The machine's boundary at `at` ([`ResidencyGlue::at_boundary`]), its
    /// report logged when a binary asked.
    fn at_boundary(&mut self, stream: &CudaStream, at: BoundaryAt) -> Result<(), GpuError> {
        self.residency_ready()?;
        match self.residency_parts() {
            Some(ResidencyParts { glue, hybrid, .. }) => glue.at_boundary(hybrid, stream, at),
            None => Ok(()),
        }?;
        self.residency_moved()
    }

    /// The tier's answer ([`crate::host::HostTier::boundary_due`]); `false` on a load with no
    /// tier.
    fn boundary_due(&self) -> bool {
        self.host_tier().is_some_and(|t| t.boundary_due())
    }

    /// The pass the last boundary opened keeping `kept` rows
    /// ([`ResidencyGlue::keep_rows`]).
    fn keep_rows(&mut self, kept: KeptRows, kind: PassKind) -> Result<(), GpuError> {
        match self.residency_parts() {
            Some(ResidencyParts { glue, hybrid, .. }) => glue.keep_rows(hybrid, kept, kind),
            None => Ok(()),
        }
    }

    /// The machine reset to its seed ([`ResidencyGlue::reset`]).
    fn residency_reset(&mut self, stream: &CudaStream) -> Result<Option<ResetReport>, GpuError> {
        self.residency_ready()?;
        let moved = match self.residency_parts() {
            Some(ResidencyParts { glue, hybrid, .. }) => glue.reset(hybrid, stream),
            None => Ok(None),
        };
        self.residency_moved()?;
        moved
    }

    /// The machine to a new seed ([`ResidencyGlue::reseed`]).
    fn residency_reseed(
        &mut self,
        stream: &CudaStream,
        order: &[&[u32]],
    ) -> Result<Option<ResetReport>, GpuError> {
        self.residency_ready()?;
        let moved = match self.residency_parts() {
            Some(ResidencyParts { glue, hybrid, .. }) => glue.reseed(hybrid, stream, order),
            None => Ok(None),
        };
        self.residency_moved()?;
        moved
    }

    /// The machine's rule ([`crate::host::HostTier::swap`]).
    fn residency_rule(&self) -> Option<&SwapRule> {
        self.hybrid()
            .swap()
            .map(crate::host::swap::SwapMachine::rule)
    }

    /// The machine stopped before anything of the body frees
    /// ([`ResidencyGlue::stop`]).
    fn stop_residency(&mut self) {
        if let Some(ResidencyParts { glue, hybrid, .. }) = self.residency_parts() {
            glue.stop(hybrid);
        }
    }

    /// The tier's nodes closed ([`Hybrid::close_nodes`]).
    fn close_nodes(&mut self) -> Result<(), GpuError> {
        self.hybrid_mut().close_nodes()
    }

    /// The machine started once the body's pieces are sized
    /// ([`ResidencyGlue::start`]).
    fn start_residency(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        match self.residency_parts() {
            Some(ResidencyParts {
                glue,
                hybrid,
                slots,
            }) => glue.start(hybrid, gpu.context(), gpu.stream(), Arc::clone(slots)),
            None => Ok(()),
        }
    }
}

/// The fault word after a prompt group's walk on a body with a host tier: a
/// fault the group raised on the expert tier is the call's error, as the
/// stage card's is (the first layer wins), named `what`; `Ok(false)` for a
/// group with none. The last group's stage word rides the head's readback
/// ([`crate::GpuModel::run_rows`]), so with `last` it returns that the head
/// was enqueued and reads only the tier's word; an inner group reads both
/// words here.
pub fn read_fault<E: HostExperts>(
    what: &'static str,
    gpu: &Gpu,
    hybrid: &mut Hybrid<E>,
    last: bool,
) -> Result<bool, GpuError> {
    let tier = hybrid.tier_fault()?;
    if last {
        return match tier {
            Some(t) => Err(GpuError::fault(
                what,
                read_cards(&[gpu.fault()?, Some(t)]).unwrap_or(t),
            )),
            None => Ok(true),
        };
    }
    match read_cards(&[gpu.fault()?, tier]) {
        Some(fault) => Err(GpuError::fault(what, fault)),
        None => Ok(false),
    }
}

/// A prompt call `run` of `m` as one residency pass: its boundary before it
/// and none inside ([`GpuModel::pass_boundary`]), so the slot map is one map
/// for the whole call, and 0 rows kept after it, whatever it returned — the
/// residency rule counts decode rows only, and the batch service notes no id.
/// Nothing more on a load with no residency machine. The call is a guarded
/// prompt call ([`GpuModel::prompt_busy`], unless its caller holds one), so
/// the frees hold its boundary takes lasts until `run` has served its pass.
pub fn prompt_pass<B: ChainBody, T>(
    m: &mut GpuModel<B>,
    run: impl FnOnce(&mut GpuModel<B>) -> Result<T, GpuError>,
) -> Result<T, GpuError> {
    let _call = m.prompt_busy();
    m.pass_boundary()?;
    let r = run(m);
    let kept = m.keep_rows(KeptRows::prefix(0), PassKind::Prompt);
    // The call's own error first: a keep refused after a failed call is its echo.
    let v = r?;
    kept?;
    Ok(v)
}

/// A prompt call from `from` that failed with `e`, its positions taken back:
/// to `from` when the body's stores grant it, else to the cut `keep` names
/// (the family's keep rule, run on the failed model), which the error then
/// names as the cut the `grant` grant. A fault poisons the model and is
/// returned as it came, as is any error of a poisoned model: nothing runs on
/// it until a reset. `shape` is the family's own error for the two named
/// outcomes, so each engine's error text stays its own.
pub fn take_back<B: Rollback>(
    m: &mut GpuModel<B>,
    from: u32,
    e: GpuError,
    keep: impl FnOnce(&mut GpuModel<B>) -> Result<u32, GpuError>,
    grant: &str,
    shape: impl FnOnce(String) -> GpuError,
) -> GpuError {
    if matches!(e, GpuError::Fault { .. }) || m.poisoned().is_some() {
        return e;
    }
    let kept = match keep(m) {
        Ok(kept) => kept,
        Err(b) => return b,
    };
    match m.rollback(kept) {
        Ok(()) if kept == from => e,
        Ok(()) => shape(format!(
            "a prompt call from position {from} failed ({e}); its positions are taken back and \
             the model stands at {kept}, the cut the {grant} grant"
        )),
        Err(r) => shape(format!(
            "a prompt call from position {from} failed ({e}), and taking it back failed too ({r})"
        )),
    }
}

/// The steps feed of a prompt call under `residency`, refused by name when a
/// machine runs: each prompt id would end a decode pass the residency rule
/// counts, where a prompt call keeps 0 rows ([`prompt_pass`]).
pub fn refuse_steps_feed(residency: Residency) -> Result<(), GpuError> {
    match residency {
        Residency::Off => Ok(()),
        Residency::Mid { .. } => Err(GpuError::Shape {
            what: "BLOOMERY_PREFILL",
            detail: "steps beside BLOOMERY_RESIDENCY: each prompt id would end a decode pass \
                     the residency rule counts, where the prompt call keeps 0 rows; use \
                     BLOOMERY_PREFILL=batch or BLOOMERY_RESIDENCY=off"
                .to_string(),
        }),
    }
}
