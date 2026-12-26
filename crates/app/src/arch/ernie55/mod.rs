//! The ERNIE 5.5 Flash session: [`Body`] behind the common hybrid owner's shape ([`super::Batch`]),
//! planned once by the common routed planner over the family's [`PlanInputs`] (every layer's dense
//! part and the stores on the stage card, each routed layer's card share of its experts by the
//! common card leg's rule, the rest on the host tier) and loaded by the body's placed constructor
//! ([`Body::open_placed`]) under the session's residency word. `file` is a GGUF split or a
//! checkpoint folder: the body reads either. The load carries the prompt pass, and a prompt runs as
//! its units ([`prompt`]): each layer whole where the card holds its experts, each hosted layer's
//! host experts read once for a unit's rows through the host tier's batch port. Either way the
//! head's argmax after the last id is the call's. An HCA layer's window ring and compressor rings
//! hold the position they stand at alone, so a cut keeps every held position, the empty model, or
//! a checkpoint: each prompt call takes one at its start and at its end ([`Body::kept`]), which a
//! request that extends the last prompt returns to. One resident sequence: the parts hold one
//! sequence's caches.

use std::num::NonZeroUsize;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::route_dial::{RouteDials, RouteSetup};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_ernie55::body::Body;
use bloomery_gpu_ernie55::{PASS_ROWS, prompt};
use bloomery_levers::HostCfg;
use gguf::Split;
use model::arch::ernie55::place::PlanInputs;
use model::placement::Plan;
use runtime::seqstate::Kept;

use super::{Batch, ResidentSequences, cut_checkpointed};
use crate::Keep;

const WHAT: &str = "ernie55 session";

impl Batch for Body {
    type Inputs = PlanInputs;
    type Sequences = ResidentSequences;

    const WHAT: &'static str = self::WHAT;

    /// The file as the plan reads it: every part the program does not run is refused by name.
    fn read(file: &Split) -> Result<PlanInputs, GpuError> {
        PlanInputs::read(file).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The placed load on stage card 0 with the prompt pass. An MTP draft is the default refusal:
    /// the file carries none.
    fn open_placed(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        residency: Residency,
        _slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        Body::open_placed(file, (plan, inputs), 0, host, (Some(PASS_ROWS), residency))
    }

    /// The router levers of the load: `dials`, and the mask and the census files of the environment the
    /// binary already checked at `main` (`BLOOMERY_ROUTE_MASK`, `BLOOMERY_ROUTE_CENSUS`), either set
    /// without a dial too. Before the first step, so the capture holds their launches.
    fn set_route_dials(
        m: &mut GpuModel<Body>,
        dials: &RouteDials,
        _drafted: bool,
    ) -> Result<(), GpuError> {
        let setup = RouteSetup::with_env_files(*dials)?;
        if setup.any() {
            let (gpu, w, body) = m.body_parts(WHAT)?;
            body.set_route_dials(gpu, w, &setup)?;
        }
        Ok(())
    }

    /// Refused by name: the prompt is [`Batch::prompt`]'s pass units or steps, so nothing calls a
    /// batch.
    fn batch(
        _gpu: &Gpu,
        _w: &Weights,
        _body: &mut Body,
        _head: &mut Head,
        ids: &[u32],
        _at: u32,
    ) -> Result<bool, GpuError> {
        Err(GpuError::shape(
            WHAT,
            format!(
                "a batch of {} ids: the prompt runs as the pass's units or one id at a time",
                ids.len()
            ),
        ))
    }

    /// No prompt group: a prompt runs as the pass's units or stepped.
    fn group(_m: &mut GpuModel<Body>, _g: usize) -> Result<bool, GpuError> {
        Ok(false)
    }

    /// The ids as the pass's units ([`prompt`]), one residency pass, and the call's checkpoints;
    /// a body opened without the pass by hand steps them.
    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt(m, ids)
    }

    /// [`Body::kept`]: every position, the empty model, or the nearest checkpoint at or below
    /// `n`.
    fn keepable(m: &GpuModel<Body>, n: u32) -> u32 {
        <Body as Keep>::kept(m, n).at
    }

    /// [`Body::kept`].
    fn kept(m: &GpuModel<Body>, n: u32) -> Kept {
        m.body(WHAT)
            .map_or_else(|_| Kept::rule(n, m.pos(), 0), |b| b.kept(n, m.pos()))
    }

    /// [`cut_checkpointed`]: the checkpoints are the only positions a cut takes back.
    fn cut(m: &mut GpuModel<Body>, n: u32) -> Result<(), GpuError> {
        cut_checkpointed(m, n)
    }
}
