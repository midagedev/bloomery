//! GLM-5.4's prompt calls through the common walk's host streaming (`BLOOMERY_XSTREAM`,
//! [`bloomery_gpu_deepseek41::prompt_walk`]): the family hands the walk its facts as data — the floor a
//! pick admits from, no card tail record, and under `split` the stream's wait bound — and runs no stream
//! code of its own.
//!
//! A looped layer is picked for and streamed at each of its visits, by the rows that visit routed. What
//! a call moved goes back at its end and not a layer at a time (`Body::count_visits`), since the second
//! visit picks a layer again after the first one's return would have run.

use bloomery_gpu::host::swap_source::DEADLINE;
use bloomery_gpu::host::xstream::{XMode, XStreamBody};
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::prompt_body;
use bloomery_gpu_deepseek41::prompt_walk::{SplitFacts, StreamFacts};
use model::arch::glm_loop::place;

use crate::body::Body;

/// The least count a pick admits from on a load whose lane never probed: the V4.1 walk's floor (its flow
/// model's threshold), held as a share of the unit's rows, one row in four of a unit at a group of one.
pub const STREAM_FLOOR: u32 = 32 * (place::PROMPT_ROWS / 128) as u32;
const _: () = assert!(place::PROMPT_ROWS.is_multiple_of(128));

/// What the family hands the walk ([`StreamFacts`]).
pub(crate) const FACTS: StreamFacts = StreamFacts {
    floor: STREAM_FLOOR,
    tail_us_per_card_pick: 0.0,
    split: Some(SplitFacts { deadline: DEADLINE }),
};

impl XStreamBody for Body {
    fn set_xstream(&mut self, gpu: &Gpu, mode: XMode) -> Result<(), GpuError> {
        prompt_body::set_xstream(self, gpu, mode)
    }

    fn xstream_word(&self) -> String {
        prompt_body::xstream_word(self)
    }
}
