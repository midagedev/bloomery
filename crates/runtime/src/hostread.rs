//! What a prompt call reads of its sequence's K/V over the card's link, before it runs, on a load whose K/V pages
//! go to the host past the card's room.
//!
//! A row of the call reads the planes' rows of the positions up to its own, [`PromptRead::picks`] of them at most,
//! and those on the host cross the link for every one of them: a prompt of 42,001 ids whose planes lie on the host
//! reads 1.7 TB in place, one of 400 ids 1.6 GB. A card copy of one layer's planes ([`CardCopy`]) brings each host
//! row over once a unit instead. [`PromptRead::link_bytes`] counts both from where the pages lie, the pages the call
//! still asks and the card's room, as the card body's own rules place them, so a caller that can make room first (an
//! idle sequence's pages) sees what that room is worth. Pages say what share of the rows the host holds and never
//! how many rows there are: a page holds thousands of positions, most of them past a short sequence's end.
//! Pure arithmetic: nothing here names a model or asks a device.

/// A prompt call on a sequence whose planes may lie on the host. Page bytes, summed over the layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptRead {
    /// The rows of the call and the most of them one unit (a ubatch) runs.
    pub rows: u64,
    pub unit: u64,
    /// The positions the sequence holds after it.
    pub through: u64,
    /// The rows of the planes one row of the call reads, where there are as many.
    pub picks: u64,
    /// The bytes one position's rows of the planes take.
    pub row: u64,
    /// The planes' pages those positions lie on, on either side.
    pub pages: u64,
    /// Those of them that lie on the host and stay there.
    pub hosted: u64,
    /// The planes' pages the call still asks, `page` bytes each, on the host once the card has no room for a whole
    /// one.
    pub planes: u64,
    pub page: u64,
    /// The card's free bytes, and those of them no page of the planes takes.
    pub free: u64,
    pub kept: u64,
    pub copy: Option<CardCopy>,
}

/// The card copy of one layer's planes that a unit reads host pages through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardCopy {
    /// The card bytes it takes to open: 0 for one that is open.
    pub asks: u64,
    /// The card's bytes left free beside it.
    pub leaves: u64,
    /// The bytes of the sequence's own card pages that may go to the host to make room for it.
    pub moves: u64,
}

impl PromptRead {
    /// The bytes of the planes' new pages that go to the host where `taken` more bytes of the card are gone.
    fn spills(&self, free: u64, taken: u64) -> u64 {
        let room = free.saturating_sub(self.kept.saturating_add(taken));
        self.planes.saturating_sub(room - room % self.page.max(1))
    }

    /// The rows of the planes the rows of the first `n` positions read: each those up to its own position,
    /// [`PromptRead::picks`] of them at most.
    fn picked(&self, n: u64) -> u128 {
        let (n, picks) = (u128::from(n), u128::from(self.picks));
        let rise = n.min(picks);
        rise * (rise + 1) / 2 + (n - rise) * picks
    }

    /// The bytes the call reads over the link: in place, or through the copy where it opens and that is less; 0
    /// where no page of the planes lies on the host.
    #[must_use]
    pub fn link_bytes(&self) -> u64 {
        let start = self.through.saturating_sub(self.rows);
        // The bytes of `rows` rows of the planes that lie on the host, `host` bytes of their pages being there.
        let there = |rows: u128, host: u64| {
            rows * u128::from(self.row) * u128::from(host) / u128::from(self.pages.max(1))
        };
        let host = self.hosted + self.spills(self.free, 0);
        let in_place = there(self.picked(self.through) - self.picked(start), host);
        let copied = self.copy.and_then(|c| {
            let short = c.asks.saturating_add(c.leaves).saturating_sub(self.free);
            let opens = c.asks == 0 || short <= c.moves;
            opens.then(|| {
                let short = if c.asks == 0 { 0 } else { short };
                let host = self.hosted + short + self.spills(self.free + short, c.asks);
                // A unit brings the positions up to its own end.
                let unit = u128::from(self.unit.max(1));
                let units = u128::from(self.rows).div_ceil(unit);
                let ends = units * u128::from(start)
                    + unit * (units * units.saturating_sub(1) / 2)
                    + u128::from(self.rows);
                there(ends, host) + 2 * u128::from(short)
            })
        });
        let least = copied.map_or(in_place, |c| c.min(in_place));
        u64::try_from(least).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    /// Qwen4-35B-A3B's ten selecting layers, f16: 2 MiB pages of 4,096 positions, four a layer.
    const ROW: u64 = 40 * 2 * MIB;
    const LAYER: u64 = 512 * MIB;
    /// One position of them: a page row over its positions.
    const POSITION: u64 = ROW / 4_096;

    fn planes(positions: u64) -> u64 {
        positions.div_ceil(4_096) * ROW
    }

    /// A prompt of `rows` ids from an empty slot, the card holding `past` bytes past what it keeps.
    fn fresh(rows: u64, past: u64) -> PromptRead {
        let kept = 1_024 * MIB;
        PromptRead {
            rows,
            unit: 4_096,
            through: rows,
            picks: 2_048,
            row: POSITION,
            pages: planes(rows),
            hosted: 0,
            planes: planes(rows),
            page: 2 * MIB,
            free: kept + past,
            kept,
            copy: Some(CardCopy {
                asks: LAYER,
                leaves: kept,
                moves: 0,
            }),
        }
    }

    /// The measured pair: 42,001 ids beside an idle conversation, with 1,400 MiB of the card free, of which 96 MiB
    /// are past what it keeps, and with 3,000. The first reads in place what takes 75 s at 20 GB/s; the second
    /// reads nothing. Less than a page of room holds none. Mutants: `spills` without `kept` (the first reads
    /// nothing), or by the byte (the last two differ).
    #[test]
    fn a_prompt_reads_in_place_what_the_card_has_no_room_for() {
        let short = fresh(42_001, 96 * MIB);
        assert_eq!(short.spills(short.free, 0), planes(42_001) - 96 * MIB);
        let bytes = short.link_bytes();
        assert!((1_400..1_700).contains(&(bytes / 1_000_000_000)), "{bytes}");
        assert_eq!(fresh(42_001, 1_696 * MIB).link_bytes(), 0);
        assert_eq!(fresh(42_001, planes(42_001)).link_bytes(), 0);
        let none = PromptRead {
            free: 0,
            ..fresh(42_001, 0)
        };
        assert_eq!(none.spills(0, 0), planes(42_001), "no more than it asks");
        let part = fresh(42_001, 2 * MIB - 1);
        assert_eq!(part.link_bytes(), fresh(42_001, 0).link_bytes());
    }

    /// A prompt reads the rows up to each of its own, at most the picks: a short one a triangle of them, whatever
    /// its pages hold past its end, so 400 ids do not pay for a conversation of 42,001 at 32 bytes read a byte it
    /// holds, and 1,800 do. Mutants: every row reading the picks (the first count past `through`); the bytes of
    /// the pages in place of the rows' (400 ids read 33 GB); a sum from the first position for a later turn.
    #[test]
    fn a_prompt_reads_the_rows_up_to_each_of_its_own() {
        for (start, rows) in [
            (0, 1),
            (0, 400),
            (0, 2_048),
            (0, 2_049),
            (0, 9_000),
            (3_000, 700),
        ] {
            let through = start + rows;
            let read = PromptRead {
                rows,
                through,
                pages: planes(through),
                hosted: planes(through),
                planes: 0,
                copy: None,
                ..fresh(rows, 0)
            };
            let picked: u64 = (start + 1..=through).map(|live| live.min(2_048)).sum();
            assert_eq!(read.link_bytes(), POSITION * picked, "{start} + {rows}");
        }
        let paid = 32 * planes(42_001);
        let of = |rows| {
            let copy = None;
            PromptRead {
                copy,
                ..fresh(rows, 0)
            }
            .link_bytes()
        };
        assert_eq!(of(400), 1_642_496_000);
        assert!(of(1_600) < paid && paid < of(1_800), "{} {paid}", of(1_600));
    }

    /// Room for the copy and not for the planes costs a hundredth of the reads in place: every unit brings the
    /// host rows once. The copy's own bytes push planes to the host, and pages the sequence may move make its
    /// room where the card has none. Mutants: the copy opened without its room (the first pair equal); its bytes
    /// not taken from the planes'; `moves` not read (the last two equal).
    #[test]
    fn room_for_the_copy_alone_ends_the_reads_in_place() {
        let at = |past| fresh(42_001, past).link_bytes();
        let (under, over) = (at(LAYER - MIB), at(LAYER));
        assert!(under > 50 * over, "{under} in place, {over} copied");
        // All of the planes on the host: ten whole units end at 4,096, 8,192 and so on, the last at 42,001.
        assert_eq!(over, POSITION * (4_096 * 55 + 42_001));

        // A turn of 1,000 on 40,960 positions, a quarter of the planes on the card and none of it free.
        let turn = |moves| PromptRead {
            rows: 1_000,
            through: 41_960,
            pages: planes(41_960),
            hosted: planes(40_960) * 3 / 4,
            planes: ROW,
            free: 1_024 * MIB,
            copy: Some(CardCopy {
                asks: LAYER,
                leaves: 1_024 * MIB,
                moves,
            }),
            ..fresh(42_001, 0)
        };
        assert!(turn(0).link_bytes() > 10 * turn(LAYER).link_bytes());
        let open = PromptRead {
            copy: Some(CardCopy {
                asks: 0,
                leaves: u64::MAX,
                moves: 0,
            }),
            ..turn(0)
        };
        assert!(
            open.link_bytes() < turn(LAYER).link_bytes(),
            "nothing moves"
        );
    }

    /// A prompt of a few rows on a deep sequence reads in place less than a copy brings. Mutant: the copy taken
    /// wherever it opens.
    #[test]
    fn a_few_rows_read_in_place() {
        let few = PromptRead {
            rows: 8,
            through: 40_968,
            pages: planes(40_968),
            hosted: planes(40_960),
            planes: 0,
            ..fresh(42_001, LAYER)
        };
        // Ten rows of pages of eleven on the host.
        let in_place = 8 * 2_048 * POSITION * 10 / 11;
        assert_eq!(few.link_bytes(), in_place);
        assert_eq!(PromptRead { copy: None, ..few }.link_bytes(), in_place);
    }
}
