//! The Hy4-flash session: [`Body`] behind the common hybrid owner's shape ([`super::Batch`]),
//! planned once by the common hybrid planner (every layer's dense part and the stores on the stage
//! card, each routed layer's card share of its experts beside them, the rest on the host tier) and
//! loaded by the body's placed constructor ([`Body::open_placed_with`], with or without the placed
//! prompt pass) under the session's residency word. A load with the pass runs a prompt as passes
//! of its rows ([`prompt_placed`], one residency pass), the host's experts read once a pass; one
//! without it steps the ids one at a time ([`GpuModel::step`] over the slice). Either way the head's
//! argmax after the last id is the call's. A window layer's ring, a sparse layer's index ring and the
//! engram history hold the position they stand at alone, so a cut keeps every held position, the empty
//! model, or a checkpoint ([`Body::kept`]): each prompt call takes one at its start and at its end, where
//! its caller says a user's message opens in it ([`Body::turns_of`]), and every 65,536 positions
//! ([`bloomery_gpu_hy4::seq`]). Each resident sequence owns its stores, its engram history and its
//! checkpoints ([`ResidentSequences`]).

use std::num::NonZeroUsize;

use bloomery_gpu::checkpoint::{prompt_closing, prompt_marked};
use bloomery_gpu::dspark::latent_draft::BlockTarget;
use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_hy4::dfly::{DflyTarget, Tapped};
use bloomery_gpu_hy4::{Body, MAX_ROWS, prompt_placed, seq, verify_bytes};
use bloomery_levers::{HostCfg, PromptLast};
use gguf::Split;
use model::arch::hy4::place::PlanInputs;
use model::placement::Plan;
use model::placement::heads::{HeadLayout, model_row_heads};
use runtime::prompt::CallEnd;
use runtime::seqstate::Kept;

use super::{Batch, HybridCfg, ResidentSequences, cut_checkpointed};
use crate::{Keep, Session, SessionError};

const WHAT: &str = "hy4 session";

/// The checkpoints each sequence pins at the load, into the plan's host term
/// ([`seq::checkpoint_host`]). The one pricing of a run's plan and of the load's, which refuses a plan
/// that counted other bytes.
pub fn configure(inputs: &mut PlanInputs) {
    inputs.checkpoints = Some(seq::checkpoint_host(&inputs.hp));
}

impl Batch for Body {
    type Inputs = PlanInputs;
    type Sequences = ResidentSequences;

    const WHAT: &'static str = self::WHAT;

    /// The file as the plan reads it: every part the body does not run is refused by name.
    fn read(file: &Split) -> Result<PlanInputs, GpuError> {
        PlanInputs::read(file).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// [`configure`].
    fn configure(inputs: &mut PlanInputs, _cfg: &HybridCfg) -> Result<(), GpuError> {
        configure(inputs);
        Ok(())
    }

    /// The placed load on stage card 0 under `residency` ([`Body::open_placed_with`]): a `mid`
    /// word runs the common machine over the card's routed stacks and the slot map the step reads.
    /// The load makes one sequence; the session adds the rest ([`ResidentSequences`]).
    fn open_placed(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        residency: Residency,
        _slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        Body::open_placed_with(
            crate::split_of(file, WHAT)?,
            (plan, inputs),
            0,
            host,
            (None, residency),
        )
    }

    /// [`Batch::open_placed`]: the inputs' verify term, which [`Batch::configure_draft`] set, makes
    /// the draft's verify.
    fn open_placed_drafted(
        file: Model,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        host: HostCfg,
        residency: Residency,
        slots: NonZeroUsize,
    ) -> Result<GpuModel<Body>, GpuError> {
        <Body as Batch>::open_placed(file, plan, inputs, host, residency, slots)
    }

    /// The file has no next-token layer the engine runs; a draft beside it (the lookup, a block
    /// draft) runs the body's verify, whose bytes at the file's longest context the plan reserves
    /// ([`verify_bytes`]), with the head of each width a window captures.
    fn configure_draft(inputs: &mut PlanInputs) -> Result<(), GpuError> {
        let heads = model_row_heads(&inputs.model, true, HeadLayout::One, 2..=MAX_ROWS)
            .map_err(|e| GpuError::plan(WHAT, format!("the verify's heads: {e}")))?;
        inputs.verify_reserve = verify_bytes(&inputs.hp, inputs.hp.n_ctx_train)? + heads.bytes();
        Ok(())
    }

    /// Refused by name: the placed pass is the body's own walk ([`Batch::prompt`]), so nothing
    /// calls a batch.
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
                "a batch of {} ids: the body has no rows pass, its prompt is the placed pass or steps",
                ids.len()
            ),
        ))
    }

    /// No prompt group: the ids are the pass's or stepped.
    fn group(_m: &mut GpuModel<Body>, _g: usize) -> Result<bool, GpuError> {
        Ok(false)
    }

    /// The ids from the model's position, and the call's checkpoints ([`prompt_marked`]): as
    /// placed passes when the load has one ([`prompt_placed`]: the call one residency pass, 0 rows
    /// kept), else stepped, each step owning its residency pass, so no outer
    /// [`prompt_pass`](bloomery_gpu::host::served::prompt_pass) wraps the ids. An image prompt
    /// takes its checkpoints at the call's two ends only.
    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_marked(m, ids, |m, seg| {
            if m.body("hy4::Batch::prompt")?.pass_rows().is_none() {
                return m.step(seg);
            }
            prompt_placed(m, seg)
        })
    }

    /// A closing call that folds ([`Batch::closes`]) runs its last id as the last pass's last row
    /// ([`prompt_closing`]); any other is [`Batch::prompt`].
    fn prompt_call(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<Option<u32>, GpuError> {
        if end == CallEnd::Close && <Body as Batch>::closes(m, ids.len())? {
            return prompt_closing(m, ids, prompt_placed).map(Some);
        }
        <Body as Batch>::prompt(m, ids).map(Some)
    }

    /// Every call of an id on a load with the placed pass, a call of the last id alone too: a
    /// prompt's ids are the pass's rows whatever a request kept of them. None where the pass's shape
    /// steps a prompt's last id ([`PromptLast::Step`]).
    fn closes(m: &GpuModel<Body>, n: usize) -> Result<bool, GpuError> {
        let pass = m.body(WHAT)?.pass();
        Ok(n > 0 && pass.is_some_and(|p| p.shape().last == PromptLast::Pass))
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

/// The DFly2.1 block draft's target: the body's tapped stores and rows on the session's card
/// ([`Tapped`], armed by [`bloomery_gpu_hy4::arm_draft`] before the first capture). Refused by name
/// with a call of the session in flight.
impl DflyTarget for Session<Body> {
    fn with_block<R>(
        &mut self,
        layers: &[usize],
        f: impl FnOnce(&Gpu, &mut dyn BlockTarget) -> Result<R, GpuError>,
    ) -> Result<R, SessionError> {
        self.idle("a draft's block")?;
        let (gpu, _, body) = self.model_mut().body_parts(WHAT)?;
        Ok(f(gpu, &mut Tapped::new(body, layers))?)
    }
}
