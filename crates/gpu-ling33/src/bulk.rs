//! Ling 3.3's prompt calls under the common owner ([`PromptBody`]): the family's parts, what it hands the
//! walk's host streaming (`BLOOMERY_XSTREAM`), and its sizes for the long calls that stream whole layers of
//! experts ([`bloomery_gpu::host::bulk_layers`]). One such walk runs
//! [`WALK_UNITS`](model::arch::ling33::batch::WALK_UNITS) units, 16,384 ids: the copies cost the same
//! whatever its rows. A walk of few enough splits them with the host instead ([`share`]).

use std::num::NonZeroU32;

use bloomery_gpu::head::Head;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap_source::DEADLINE;
use bloomery_gpu::host::xstream::{XMode, XStreamBody};
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::prompt_body::{self, BulkArm, PromptBody, PromptParts};
use bloomery_gpu_deepseek41::prompt_walk::{BatchBufs, ShareArm, SplitFacts, StreamFacts};
use model::arch::ling33::batch::PROMPT_ROWS;
use model::arch::ling33::place::PlanInputs;
use model::arch::ling33::stream::{
    BULK_SHARE_MOST, BULK_SHARE_ROWS, BULK_SHARE_SLOTS, BULK_STAGE_GROUP, BULK_STAGE_GROUPS,
};
use model::placement::Plan;
use runtime::reseat::TOKENS;
use runtime::xsplit::Constants;

use crate::body::Body;
use crate::prefill::{WHAT, prefill};

/// The fewest ids of a walk that streams whole layers, where its cost crosses that of the units' own pass:
/// GLM-5.4's crossings (`docs/cards/glm54-bulk-cross.card`), on whole hundreds. Both costs are the experts' bytes
/// to first order, one over the link and one through the host's memory, so the ids where they cross do not
/// follow a file's bytes [derived; this model's own sitting sets them].
#[must_use]
pub const fn bulk_least(stream: XMode) -> usize {
    match stream {
        XMode::Off | XMode::Admit => 700,
        XMode::Split => 1_300,
    }
}

/// The fewest ids of a walk that shares its layers with the host. Measured on one RTX 5090 (2026-12-26): the
/// units' own pass takes 0.57 s for 34 ids and 2.4 s for 444, a prompt of 437 ids by a shared walk 1.95 s.
/// [derived] between those the pass takes 1.3 s for 192 ids and 1.6 s for 256, the walk 1.3 s and 1.5 s.
pub const SHARE_LEAST: usize = 256;

/// How a walk of [`SHARE_LEAST`] to [`BULK_SHARE_MOST`] ids splits its experts with the host.
///
/// [derived], for an expert of 15.7 M weights and 4.96 MB: the lane's 24.7 GB/s, GLM-5.4's walk of whole
/// layers (2026-12), 200 us an expert; a row on the host at that model's 29.8 us for 37.7 M weights, and
/// the listing of an expert's weights at 80 GB/s beside the lane; the front of a routed layer at 7.6 us a
/// row. Walks of 436, 1,309 and 3,699 ids on one RTX 5090 (2026-12-26) fit them within a tenth, with the
/// lane at 205 to 215 us an expert. The card's products, 0.9 us a slot, run beside the balance's copies
/// ([`bloomery_gpu::host::bulk_layers`]), so they weigh nothing here.
fn share<R: RouterEntry>() -> ShareArm {
    ShareArm {
        prices: Constants {
            lane_b_per_us: 24_700.0,
            host_us_per_col: 12.5,
            host_us_fixed: 60.0,
            card_us_fixed: 0.0,
            card_us_per_col: 0.0,
            union_burst_share: 0.0,
            card_tail_us: 0.0,
            expert_b: 0,
            experts: R::N_EXPERT,
            top_k: R::N_USED,
        },
        front_us_per_row: 7.6,
        least: SHARE_LEAST,
        most: BULK_SHARE_MOST,
        union: (BULK_SHARE_ROWS, BULK_SHARE_SLOTS),
    }
}

/// The least count a pick admits from on a load whose lane never probed: the V4.1 walk's floor (its flow
/// model's threshold), held as a share of the unit's rows, one row in four of a unit at a group of one.
const STREAM_FLOOR: u32 = 32 * (PROMPT_ROWS / 128) as u32;
const _: () = assert!(PROMPT_ROWS.is_multiple_of(128));

/// Why a load that runs `plan` streams no whole layers ([`prompt_body::plan_short`]); `None` where it can.
///
/// # Errors
/// By name: a routed stack that is not one of the file's experts.
pub fn plan_short(plan: &Plan<'_>, inputs: &PlanInputs) -> Result<Option<String>, GpuError> {
    let stacks = (&inputs.model, inputs.hp.experts.n_expert);
    prompt_body::plan_short(WHAT, plan, stacks, inputs.room_page)
}

impl<R: RouterEntry> PromptBody for Body<R> {
    type Router = R;
    const PROMPT: &'static str = WHAT;
    const FACTS: StreamFacts = StreamFacts {
        floor: STREAM_FLOOR,
        tail_us_per_card_pick: 0.0,
        split: Some(SplitFacts { deadline: DEADLINE }),
    };

    const RESEAT: Option<NonZeroU32> = Some(TOKENS);

    fn bulk_arm() -> BulkArm {
        BulkArm::lent(bulk_least, (BULK_STAGE_GROUP, BULK_STAGE_GROUPS)).shared(share::<R>())
    }

    fn parts(&mut self) -> PromptParts<'_, R> {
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

    /// The turns' starts and the tail's ([`Body::turns_of`]).
    fn walk_points(&self) -> Vec<u32> {
        let tail = self.tail.filter(|p| !self.turns.contains(p));
        self.turns.iter().copied().chain(tail).collect()
    }

    fn feed(
        &mut self,
        at: (&Gpu, &Weights),
        head: &mut Head,
        ids: &[u32],
        pos: u32,
    ) -> Result<bool, GpuError> {
        prefill(at, self, head, ids, pos)
    }
}

impl<R: RouterEntry> XStreamBody for Body<R> {
    fn set_xstream(&mut self, gpu: &Gpu, mode: XMode) -> Result<(), GpuError> {
        prompt_body::set_xstream(self, gpu, mode)
    }

    fn xstream_word(&self) -> String {
        prompt_body::xstream_word(self)
    }
}
