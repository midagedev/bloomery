//! The long prompt of a placed qwen4exp load: walks whose every routed expert is read on the card, each
//! layer's off-card experts copied there a layer ahead (`BLOOMERY_BULK_PROMPT`). What decides it before
//! anything runs: from how many ids it takes less time than the ubatches ([`bulk_least`]), how many rows a
//! walk holds ([`BULK_WALK_ROWS`]), and how its copies are staged.
//!
//! A walk copies the same bytes whatever its rows: every expert the card does not hold, once. A ubatch's
//! walk copies its own pick of them again for every ubatch and waits for the host's sums. So a prompt of a
//! few ubatches pays for the copies, and past the rows where the card's work is as long as the copies a
//! longer walk saves nothing more.

use super::place::UBATCH_PLANNED;

/// The segments the copies land in, a whole layer's experts each: the card reads one while the next
/// layer's lands in the other.
pub const BULK_SEGMENTS: usize = 2;

/// The most rows of a walk. Their streams and what else crosses from a layer to the next take
/// 30.7 kB a row, borrowed of the card's experts for the call. At the copies' rate the card's work is as
/// long as a layer's copies from about 5,000 rows on [derived, Flash-Next's GSQ-RCO file on an RTX 5090].
pub const BULK_WALK_ROWS: usize = 16_384;
const _: () = assert!((BULK_WALK_ROWS as u64).is_multiple_of(UBATCH_PLANNED));

/// The lane stages whole experts in pinned host memory, [`BULK_STAGE_GROUPS`] groups of this many, 14 MB
/// a group of Flash-Next's GSQ-RCO file.
pub const BULK_STAGE_GROUP: usize = 8;
/// The groups the lane's staging holds at once.
pub const BULK_STAGE_GROUPS: usize = 6;

/// What a ubatch of [`UBATCH_PLANNED`] rows takes, in ms: the wall of one in a prompt of 38,987 ids on an
/// RTX 5090 whose card holds 14,000 of Flash-Next's 24,576 experts.
const UNIT_MS: u64 = 930;

/// The copies' rate in bytes a ms: under the lane's 27.9 GB/s on PCIe 5, for a host that gives less.
const COPY_BYTES_A_MS: u64 = 25_000_000;

/// What a walk takes beside its copies, in ms: the lent slots' way back and the pick behind the call
/// [derived: 1,700 experts of 1.75 MB at the copies' rate].
const BESIDE_MS: u64 = 125;

/// The fewest ids of a walk of whole layers that copies `host_bytes`, the bytes of the experts the card
/// does not hold: twice the rows where its time and the ubatches' are the same, in whole ubatches and two
/// of them at the least. Twice, because both lines come of one file on one card.
#[must_use]
pub fn bulk_least(host_bytes: u64) -> usize {
    let whole_ms = host_bytes / COPY_BYTES_A_MS + BESIDE_MS;
    let rows = (2 * whole_ms)
        .saturating_mul(UBATCH_PLANNED)
        .div_ceil(UNIT_MS)
        .max(2 * UBATCH_PLANNED)
        .next_multiple_of(UBATCH_PLANNED);
    usize::try_from(rows).unwrap_or(usize::MAX)
}

/// Whether a call of `n` ids runs as walks of whole layers of at most `most` rows, where the least is
/// `least` ids a walk: its walks hold as many on the average.
#[must_use]
pub const fn bulk_asks(n: usize, least: usize, most: usize) -> bool {
    n > 0 && most > 0 && n >= least.saturating_mul(n.div_ceil(most))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 10,510 experts of 1.75 MB cross in 735 ms: the lines meet at 3,788 ids, so from 8,192. Mutant: the
    /// crossing itself as the least gives two ubatches whatever the bytes, and the heavier file's 12,288.
    #[test]
    fn the_least_call_follows_the_bytes_a_walk_copies() {
        assert_eq!(bulk_least(10_510 * 1_750_000), 8_192);
        assert_eq!(bulk_least(0), 8_192);
        assert_eq!(bulk_least(60_000_000_000), 24_576);
    }

    /// A call past one walk asks the least of each. Mutant: `n >= least` sends 20,000 ids of a file whose
    /// walks pay from 12,288 on two walks of 10,000.
    #[test]
    fn every_walk_of_a_call_has_to_pay() {
        let most = BULK_WALK_ROWS;
        assert!(!bulk_asks(8_191, 8_192, most));
        assert!(bulk_asks(8_192, 8_192, most));
        assert!(
            (8_192..200_000)
                .step_by(101)
                .all(|n| bulk_asks(n, 8_192, most))
        );
        assert!(bulk_asks(16_384, 12_288, most));
        assert!(!bulk_asks(20_000, 12_288, most));
        assert!(!bulk_asks(1_000_000, 24_576, most));
        assert!(!bulk_asks(0, 0, most));
    }
}
