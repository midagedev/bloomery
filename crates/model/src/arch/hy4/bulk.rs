//! The long prompt of a placed Hy4 load: walks whose routed layers read every expert on the card, each
//! layer's off-card experts copied there a layer ahead (`BLOOMERY_BULK_PROMPT`). What decides it before
//! anything runs: from how many ids it takes less time than the units ([`BULK_LEAST`]), how many rows a
//! walk holds ([`bulk_walk`]), and the host bytes its copies are staged in ([`bulk_host_bytes`]).
//!
//! A walk copies the same bytes whatever its rows: about 16,000 of the file's 20,992 experts, 64 GB. The
//! units' pass pays the host for every row. So the shortest walk worth running is where the two lines
//! cross, and past it a walk takes as many rows as its buffers find room for.

use super::hparams::Hparams;
use super::place::PlanInputs;
use crate::arch::names::routed_stacks;
use crate::arch::place_hybrid::stream_slot_bytes;
use crate::placement::PlacementError;

/// The segments the copies land in, a whole layer's experts each: the card reads one while the next
/// layer's lands in the other.
pub const BULK_SEGMENTS: usize = 2;

/// What a walk of whole layers takes, in ms, whatever its rows up to where the card's work is as long as
/// the copies [derived, `docs/cards/hy4bulk-pp.card`: 63.7 GB at the 24.7 GB/s the lane was measured at on
/// GLM-5.4's file, the lent slots' 4.1 GB back at the same rate, and the pick behind the call].
const WHOLE_LAYERS_MS: usize = 2_800;

/// What the units' pass takes a unit of [`UNIT_ROWS`] rows, in ms: the middle of 570 and 800, the walls of
/// 512-id and 4,096-id prompts on an RTX 5090 over their units.
const UNIT_MS: usize = 690;
const UNIT_ROWS: usize = crate::moe::UNION_MAX_COLS;

/// The fewest ids of a walk of whole layers: where the two lines cross.
pub const BULK_LEAST: usize = WHOLE_LAYERS_MS * UNIT_ROWS / UNIT_MS;
// The count the lever's text names (`bloomery_levers::BULK_PROMPT`).
const _: () = assert!(BULK_LEAST == 2_077);

/// The most rows of a walk. Its streams, rope rows and n-gram rows take 124 kB of card memory a row,
/// 2.0 GB here, borrowed of the card's experts for the call. A walk of 8,192 rows keeps the card about as
/// long as its copies take [derived], so a longer one saves only what is left of the link's share.
pub const BULK_WALK_ROWS: usize = 16_384;
const _: () = assert!(BULK_WALK_ROWS.is_multiple_of(UNIT_ROWS));

/// The lane stages whole experts in pinned host memory, [`BULK_STAGE_GROUPS`] groups of this many, 32 MB
/// a group of this file's.
pub const BULK_STAGE_GROUP: usize = 8;
/// The groups the lane's staging holds at once.
pub const BULK_STAGE_GROUPS: usize = 6;

/// The rows of each walk of a call of `n` ids: the fewest walks of at most `most` rows, as even as whole
/// units of `unit` rows make them, so no short walk is left behind the long ones. `None` where the walks
/// would hold fewer than `least` ids each on the average, which the units run in less time. `most` is
/// whole units.
#[must_use]
pub const fn bulk_walk(n: usize, least: usize, (most, unit): (usize, usize)) -> Option<usize> {
    if n == 0 || most == 0 || unit == 0 {
        return None;
    }
    let walks = n.div_ceil(most);
    if n < least.saturating_mul(walks) {
        return None;
    }
    Some(n.div_ceil(walks).next_multiple_of(unit))
}

/// The routed layers a prompt walks: the visits whose last rows' picks stay on the host for the pick
/// behind the call.
fn routed(hp: &Hparams) -> usize {
    (0..hp.n_layer).filter(|&l| !hp.dense(l)).count()
}

/// The host bytes the walks of whole layers hold for the load's life: the lane's pinned staging, by the
/// widest layer's experts, and the picks of a call's last rows ([`runtime::reseat::tail_bytes`]). Refused
/// by name as [`stream_slot_bytes`] refuses.
pub fn bulk_host_bytes(inputs: &PlanInputs) -> Result<u64, PlacementError> {
    let hp = &inputs.hp;
    let expert = stream_slot_bytes(&inputs.model, routed_stacks, hp.experts.n_expert as u64)?;
    let staged = expert.saturating_mul((BULK_STAGE_GROUP * BULK_STAGE_GROUPS) as u64);
    let picks = runtime::reseat::tail_bytes(routed(hp), hp.experts.n_used);
    Ok(staged.saturating_add(picks as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDE: (usize, usize) = (BULK_WALK_ROWS, UNIT_ROWS);

    /// A call of the least ids is one walk, one id fewer is the units'. Mutant: `n <= least` leaves the
    /// least call to the units.
    #[test]
    fn the_least_call_is_one_walk() {
        assert_eq!(bulk_walk(BULK_LEAST, BULK_LEAST, WIDE), Some(2_560));
        assert_eq!(bulk_walk(BULK_LEAST - 1, BULK_LEAST, WIDE), None);
        assert_eq!(bulk_walk(0, 0, WIDE), None);
    }

    /// The walks of a call are even: 17,000 ids are two walks of about half, not one of 16,384 and a rest of
    /// 616 that takes a whole walk's copies. Mutant: `Some(most)`.
    #[test]
    fn a_calls_walks_are_even() {
        assert_eq!(bulk_walk(16_384, BULK_LEAST, WIDE), Some(16_384));
        assert_eq!(bulk_walk(17_000, BULK_LEAST, WIDE), Some(8_704));
        assert_eq!(bulk_walk(65_536, BULK_LEAST, WIDE), Some(16_384));
        for n in (BULK_LEAST..70_000).step_by(37) {
            let rows = bulk_walk(n, BULK_LEAST, WIDE).expect("a long call");
            assert!(
                rows <= BULK_WALK_ROWS && rows.is_multiple_of(UNIT_ROWS),
                "{n}: {rows}"
            );
            assert_eq!(n.div_ceil(rows), n.div_ceil(BULK_WALK_ROWS), "{n}: {rows}");
        }
    }

    /// Where the card lends no rows beside the segments the walks are the load's own width, and a call a
    /// little past one of them stays with the units: two walks' copies would take longer.
    #[test]
    fn a_narrow_walk_asks_the_least_of_every_walk() {
        let own = (4_096, UNIT_ROWS);
        assert_eq!(bulk_walk(4_096, BULK_LEAST, own), Some(4_096));
        assert_eq!(bulk_walk(2 * BULK_LEAST - 1, BULK_LEAST, own), None);
        assert_eq!(bulk_walk(2 * BULK_LEAST, BULK_LEAST, own), Some(2_560));
        // A load whose own walk is under the least runs none at that width.
        assert_eq!(bulk_walk(50_000, BULK_LEAST, (2_048, UNIT_ROWS)), None);
    }
}
