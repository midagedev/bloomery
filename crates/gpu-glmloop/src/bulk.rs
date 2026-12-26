//! GLM-5.4's prompt calls under the common owner ([`PromptBody`]): the family's parts, and its sizes for the
//! long calls that stream whole layers of experts ([`bloomery_gpu::host::bulk_layers`]).

use bloomery_gpu::head::Head;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::xstream::XMode;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::prompt_body::{self, BulkArm, PromptBody, PromptParts};
use bloomery_gpu_deepseek41::prompt_walk::{BatchBufs, StreamFacts};
use model::arch::glm_loop::place::PlanInputs;
use model::arch::glm_loop::stream::{BULK_STAGE_GROUP, BULK_STAGE_GROUPS};
use model::placement::Plan;

use crate::body::Body;
use crate::ffn::{N_EXPERT, Router};
use crate::prefill::{T_MAX, prefill};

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

const WHAT: &str = "glm_loop prompt";

/// Why a load that runs `plan` streams no whole layers ([`prompt_body::plan_short`]); `None` where it can.
///
/// # Errors
/// By name: a routed stack that is not one of the file's experts.
pub fn plan_short(plan: &Plan<'_>, inputs: &PlanInputs) -> Result<Option<String>, GpuError> {
    let stacks = (&inputs.model, N_EXPERT);
    prompt_body::plan_short(WHAT, plan, stacks, inputs.room_page)
}

impl PromptBody for Body {
    type Router = Router;
    const PROMPT: &'static str = WHAT;
    const FACTS: StreamFacts = crate::stream::FACTS;

    fn bulk_arm() -> BulkArm {
        BulkArm::lent(bulk_least, (BULK_STAGE_GROUP, BULK_STAGE_GROUPS))
    }

    fn parts(&mut self) -> PromptParts<'_, Router> {
        PromptParts {
            units: &mut self.units,
            ffn: &mut self.ffn,
            shell: &mut self.shell,
        }
    }

    fn units(&self) -> &BatchBufs {
        &self.units
    }

    fn tier(&self) -> &TierShell<HostRun> {
        &self.shell
    }

    fn on_card(&self, l: usize) -> bool {
        self.ffn.card_has(l)
    }

    fn stored_layers(&self) -> usize {
        self.kinds.len()
    }

    /// The loop's layers twice.
    fn walk_layers(&self) -> usize {
        self.visits.len()
    }

    fn feed(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        head: &mut Head,
        ids: &[u32],
        pos: u32,
    ) -> Result<bool, GpuError> {
        prefill(gpu, w, self, head, ids, pos)
    }
}
