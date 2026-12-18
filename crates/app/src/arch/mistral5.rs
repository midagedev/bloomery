//! The Mistral 5 session: [`Body`] behind the common hybrid owner's shape ([`super::Batch`]),
//! planned once by the common routed planner over the family's [`PlanInputs`] (every block's dense
//! part and the stores on the stage card, each routed block's card share of its experts by the
//! common card leg's rule, the rest on the host tier) and loaded by the body's placed constructor
//! ([`Body::open_placed`]) at the plan's context with passes of [`PASS_ROWS`] rows. `file` is a
//! GGUF split or a checkpoint folder (MXFP4 experts read in place): the body reads either. A
//! prompt runs as the pass's units ([`Body::prompt`]), each hosted block's host experts read once
//! for a unit's rows. A GDP block's conv ring and recurrent state hold the position they stand at
//! alone, so a cut keeps every held position, the empty model, or a checkpoint: each prompt call
//! takes one at its start and at its end ([`Body::prompt_kept`]), which a request that extends
//! the last prompt returns to. One resident sequence; the body keeps every expert where the plan
//! put it for its life, so a residency word other than `off` is refused by name. A load that
//! drafts with the file's next-token block ([`HybridCfg::draft`](super::HybridCfg)) plans its
//! bytes out of the expert budget ([`add_draft`]) and arms verifies of
//! [`DEFAULT_DRAFT_DEPTH`]` + 1` rows with their heads at the open; the seat arms the block
//! itself from its source after the load.

use std::num::NonZeroUsize;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_mistral5::body::{Body, PASS_ROWS};
use bloomery_levers::HostCfg;
use gguf::Split;
use model::arch::mistral5::place::{DEFAULT_DRAFT_DEPTH, PlanInputs, add_draft, plan_inputs};
use model::placement::Plan;
use runtime::seqstate::Kept;

use super::{Batch, SingleSequence, cut_checkpointed};
use crate::Keep;

const WHAT: &str = "mistral5 session";

impl Batch for Body {
    type Inputs = PlanInputs;
    type Sequences = SingleSequence;

    const WHAT: &'static str = self::WHAT;

    /// The file as the plan reads it at passes of [`PASS_ROWS`] rows: every part the program does
    /// not run is refused by name.
    fn read(file: &Split) -> Result<PlanInputs, GpuError> {
        plan_inputs(file, PASS_ROWS).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The placed load on stage card 0 at the plan's context with the prompt pass. Refused by
    /// name: a residency word other than `off` (the body runs no residency machine).
    fn open_placed(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        asked: Residency,
        _slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        if asked != Residency::Off {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "residency {asked:?}: the mistral5 body keeps every expert where the plan \
                     put it for its life and runs no residency machine; only off is served"
                ),
            ));
        }
        let ctx = usize::try_from(plan.ctx_max)
            .map_err(|_| GpuError::shape(WHAT, format!("a plan of {} positions", plan.ctx_max)))?;
        Body::open_placed(file, (plan, inputs), 0, host, (ctx, PASS_ROWS))
    }

    /// [`Batch::open_placed`] with verifies of [`DEFAULT_DRAFT_DEPTH`]` + 1` rows armed and their
    /// heads made ([`Body::arm_verify`], [`Body::arm_verify_heads`]) before the step's capture.
    fn open_placed_drafted(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        asked: Residency,
        slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        let mut m = <Body as Batch>::open_placed(file, plan, inputs, host, asked, slots)?;
        let rows = DEFAULT_DRAFT_DEPTH + 1;
        let (gpu, w, body) = m.body_parts(WHAT)?;
        body.arm_verify(gpu, rows)?;
        body.arm_verify_heads(gpu, w, rows)?;
        Ok(m)
    }

    /// The draft's terms ([`add_draft`]) at passes of [`PASS_ROWS`] rows and verifies of
    /// [`DEFAULT_DRAFT_DEPTH`]` + 1` rows: the block, its buffers, the row states and the verify
    /// heads out of the expert budget. Refused by name: a file with no next-token block.
    fn configure_draft(inputs: &mut PlanInputs) -> Result<(), GpuError> {
        add_draft(inputs, PASS_ROWS, DEFAULT_DRAFT_DEPTH + 1).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// Refused by name: the prompt is [`Batch::prompt`]'s pass units, so nothing calls a batch.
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
                "a batch of {} ids: the prompt runs as the pass's units",
                ids.len()
            ),
        ))
    }

    /// No prompt group: a prompt runs as the pass's units.
    fn group(_m: &mut GpuModel<Body>, _g: usize) -> Result<bool, GpuError> {
        Ok(false)
    }

    /// The ids as the pass's units and the call's checkpoints ([`Body::prompt_kept`]).
    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        Body::prompt_kept(m, ids)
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
