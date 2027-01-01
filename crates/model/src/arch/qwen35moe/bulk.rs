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

/// The rows one run of a walk's card route takes, the experts of as many at once. An expert's slots go
/// through its products in tiles of 64 and each run leaves every expert's last tile part empty: ten slots a
/// row over 512 experts are 40 an expert in a run of the ubatches' 2,048 rows, whose tiles are half full, and
/// 160 in one of this many, 0.83 full [derived]. A run's buffers take about 119 kB a row, lent for the call.
pub const BULK_ROUTE_ROWS: usize = 8_192;
const _: () = assert!(BULK_ROUTE_ROWS <= BULK_WALK_ROWS);

/// The lane stages whole experts in pinned host memory, [`BULK_STAGE_GROUPS`] groups of this many, 14 MB
/// a group of Flash-Next's GSQ-RCO file.
pub const BULK_STAGE_GROUP: usize = 8;
/// The groups the lane's staging holds at once.
pub const BULK_STAGE_GROUPS: usize = 6;

/// What a ubatch of [`UBATCH_PLANNED`] rows takes, in ms: the wall of one in a prompt of 38,987 ids on an
/// RTX 5090 whose card holds 14,000 of Flash-Next's 24,576 experts.
const UNIT_MS: u64 = 930;

/// What a walk takes beside its copies, in ms: the lent slots' way back and the pick behind the call
/// [derived: 1,700 experts of 1.75 MB at 25 GB/s].
const BESIDE_MS: u64 = 125;

/// The fewest ids of a walk of whole layers that copies `host_bytes`, the bytes of the experts the card
/// does not hold, at `b_per_ms` bytes a ms, the rate of the load's own link: half more than the rows where
/// its time and the ubatches' are the same, in whole ubatches and two of them at the least. Half more,
/// because the ubatches' line is one machine's: a host that sums its experts in no time at all takes a
/// fifth off it [derived].
#[must_use]
pub fn bulk_least(host_bytes: u64, b_per_ms: u64) -> usize {
    let whole_ms = host_bytes / b_per_ms.max(1) + BESIDE_MS;
    let rows = (3 * whole_ms)
        .saturating_mul(UBATCH_PLANNED)
        .div_ceil(2 * UNIT_MS)
        .max(2 * UBATCH_PLANNED)
        .next_multiple_of(UBATCH_PLANNED);
    usize::try_from(rows).unwrap_or(usize::MAX)
}

/// The fewest ids of a walk where each row of a ubatch reads `row_bytes` of the host's K/V in place, over
/// the same link: half more than the rows whose reads alone take as long as the walk, which copies
/// `walk_bytes`, the experts and that K/V once. No walk pays for itself so where no row reads any.
#[must_use]
pub fn bulk_least_in_place(walk_bytes: u64, row_bytes: u64, b_per_ms: u64) -> usize {
    if row_bytes == 0 {
        return usize::MAX;
    }
    let bytes = walk_bytes.saturating_add(BESIDE_MS.saturating_mul(b_per_ms));
    let rows = bytes
        .saturating_mul(3)
        .div_ceil(row_bytes.saturating_mul(2));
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

    /// What the 5090's load of Flash-Next copies, 10,510 experts of 1.75 MB, and its link's stored rate.
    const FLASH: u64 = 10_510 * 1_750_000;
    const PCIE5: u64 = 21_410_000;

    /// They cross in 859 ms: the lines meet at 4,334 ids, so from 8,192. On a link of 6 GB/s they meet at
    /// 14,050, and no walk holds half more. Mutant: the crossing itself as the least sends 16,384 ids there
    /// on a walk, and a rate of 25 GB/s whatever the link's sends 8,192.
    #[test]
    fn the_least_call_follows_the_bytes_a_walk_copies_and_the_link_they_cross() {
        assert_eq!(bulk_least(FLASH, PCIE5), 8_192);
        assert_eq!(bulk_least(FLASH, 12_000_000), 12_288);
        let slow = bulk_least(FLASH, 6_000_000);
        assert_eq!(slow, 24_576);
        assert!((1..200_000).all(|n| !bulk_asks(n, slow, BULK_WALK_ROWS)));
        assert_eq!(bulk_least(0, PCIE5), 8_192);
        assert_eq!(bulk_least(3 * FLASH, PCIE5), 20_480);
    }

    /// 39,000 positions deep with 738 MB of the K/V on the host, a row reads 2,048 positions of it, 39 MB: a
    /// turn of 1,000 ids walks there, and one of 800 does not. The link's rate hardly counts, both sides
    /// cross it. Mutant: what the walk takes beside its copies left out gives 741.
    #[test]
    fn a_deep_turn_walks_sooner_where_its_ubatches_read_the_hosts_rows_in_place() {
        let hosted = 738_000_000;
        let row = hosted * 2_048 / 39_000;
        let least = |rate| bulk_least_in_place(FLASH + hosted, row, rate);
        assert_eq!(least(PCIE5), 845);
        assert_eq!(least(6_000_000), 770);
        assert_eq!(bulk_least_in_place(FLASH, 0, PCIE5), usize::MAX);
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
