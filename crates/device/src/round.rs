//! A drafted round's time, split at its marks: the walks of a chain draft or the one launch of a block draft, one
//! readback of the drafted ids, then one verify of them. The engine thread passes the [`Mark`]s in the order they are declared, and those [`Mark::on_card`] names
//! are also events on the engine's stream, so the round is split twice: the thread's wall ([`HostTimes`]) and the
//! card's ([`CardTimes`]), each split's parts summing to one round.

/// The most marks of a round that are also events on the stream: a chain's start, its walks and a verify's two ends.
pub const CARD_MARKS: usize = 12;

/// A point of a drafted round, in the round's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// The chain's first walk is about to be launched.
    Walks,
    /// A walk and the copies of what it drafted are queued: one a walk.
    Walk,
    /// A block draft, which proposes every id in one launch, is about to be staged and launched. The block runs on the
    /// draft's own stream, so neither of its marks is an event on the engine's.
    Block,
    /// The block's launches are queued.
    Queued,
    /// The drafted ids are on the host.
    Drafted,
    /// The verify's graph is about to be launched.
    Launch,
    /// The launch call returned, or was handed to a thread of its own.
    Launched,
    /// The host's share of the verify is delivered: the rows its card waits for, the host legs it serves.
    Served,
    /// A launch call on a thread of its own has answered; at [`Mark::Served`] where the engine thread made the call.
    Answered,
    /// The verify's ids are on the host.
    Read,
}

impl Mark {
    /// Whether the mark is an event on the stream too: the ends of a walk and of the verify.
    #[must_use]
    pub fn on_card(self) -> bool {
        matches!(
            self,
            Mark::Walks | Mark::Walk | Mark::Launch | Mark::Launched
        )
    }
}

/// The engine thread's wall over one round, ns. The parts sum to the time from the last round's end to this one's
/// ([`HostTimes::wall`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostTimes {
    /// The last round's end to this one's begin: the reply, the caller's turn and its next command. `None` where the
    /// engine ran anything else between them.
    pub turn: Option<u64>,
    /// The begin to the first walk's launch, or the block's.
    pub propose: u64,
    /// The walks' launches, or the block's.
    pub queue: u64,
    /// The queued draft to its ids on the host: the wait for them, and the next pass's residency boundary where it is
    /// made under the draft.
    pub draft_wait: u64,
    /// The ids to the verify's launch call; from the begin where no draft is marked.
    pub plan: u64,
    /// The launch call, or its hand-over to a thread of its own.
    pub launch: u64,
    /// The host's share after it.
    pub serve: u64,
    /// The wait, that share delivered, for the launch call on a thread of its own to answer; about 0 where it answered
    /// before, and where the engine thread made the call.
    pub answer: u64,
    /// The wait for the verify's ids.
    pub read_wait: u64,
    /// The ids to the round's end: the rows kept, the rest taken back.
    pub keep: u64,
}

impl HostTimes {
    /// The parts' sum.
    #[must_use]
    pub fn wall(&self) -> u64 {
        self.turn.unwrap_or(0)
            + self.propose
            + self.queue
            + self.draft_wait
            + self.plan
            + self.launch
            + self.serve
            + self.answer
            + self.read_wait
            + self.keep
    }
}

/// The walks and the thread's times of a round that began at `begin` and ended at `end`, `marks` its marks in the
/// order they were passed and `last` the end of the round just before it, all ns of one clock. A block draft has no walk.
/// `None` where the marks are not one draft, or none, and then one verify: a plain step, a verify whose graph was
/// captured by this round, two verifies.
#[must_use]
pub fn split(
    last: Option<u64>,
    begin: u64,
    marks: &[(Mark, u64)],
    end: u64,
) -> Option<(usize, HostTimes)> {
    let verify = marks.iter().position(|m| m.0 == Mark::Launch)?;
    let (chain, verify) = marks.split_at(verify);
    let &[
        (_, launch),
        (Mark::Launched, launched),
        (Mark::Served, served),
        (Mark::Answered, answered),
        (Mark::Read, read),
    ] = verify
    else {
        return None;
    };
    let (walks, ends) = match chain {
        [] => (0, [begin; 3]),
        [
            (Mark::Walks, first),
            walks @ ..,
            (Mark::Walk, queued),
            (Mark::Drafted, drafted),
        ] if walks.iter().all(|w| w.0 == Mark::Walk) => {
            (walks.len() + 1, [*first, *queued, *drafted])
        }
        [
            (Mark::Block, first),
            (Mark::Queued, queued),
            (Mark::Drafted, drafted),
        ] => (0, [*first, *queued, *drafted]),
        _ => return None,
    };
    let [first, queued, drafted] = ends;
    Some((
        walks,
        HostTimes {
            turn: last.map(|l| begin - l),
            propose: first - begin,
            queue: queued - first,
            draft_wait: drafted - queued,
            plan: launch - drafted,
            launch: launched - launch,
            serve: served - launched,
            answer: answered - served,
            read_wait: read - answered,
            keep: end - read,
        },
    ))
}

/// The card's time over one round, µs, between the events of [`Mark::on_card`]. Each part holds what the stream ran
/// in it and what it waited for: an event before a launch passes at once on an idle stream, so the launch's own latency
/// is in the walk's or the verify's part, and the copies behind a chain's last walk are in `to_verify`.
#[derive(Clone, Debug, PartialEq)]
pub struct CardTimes {
    /// The last verify's end to the first walk's launch; `None` with [`HostTimes::turn`].
    pub to_draft: Option<f64>,
    /// Each walk.
    pub drafts: Vec<f64>,
    /// The last walk's end to the verify's launch, the last verify's end to it where no chain is marked: a block draft's
    /// time is in it.
    pub to_verify: Option<f64>,
    pub verify: f64,
}

impl CardTimes {
    /// The parts of a round of `walks` walks from the spans between its events, in order: `gap` from the last round's
    /// last event to this one's first, `spans` from each to the next. `None` for another number of spans than such a
    /// round has.
    #[must_use]
    pub fn of(walks: usize, gap: Option<f64>, spans: &[f64]) -> Option<CardTimes> {
        let (&verify, rest) = spans.split_last()?;
        let (to_draft, drafts, to_verify) = match (walks, rest) {
            (0, []) => (None, &[][..], gap),
            (0, _) => return None,
            (_, [drafts @ .., to_verify]) if drafts.len() == walks => {
                (gap, drafts, Some(*to_verify))
            }
            _ => return None,
        };
        Some(CardTimes {
            to_draft,
            drafts: drafts.to_vec(),
            to_verify,
            verify,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Mark::{
        Answered, Block, Drafted, Launch, Launched, Queued, Read, Served, Walk, Walks,
    };
    use super::{CARD_MARKS, CardTimes, HostTimes, Mark, split};

    /// A round of two walks, its marks at distinct distances.
    const ROUND: [(Mark, u64); 9] = [
        (Walks, 1_001),
        (Walk, 1_003),
        (Walk, 1_008),
        (Drafted, 1_020),
        (Launch, 1_044),
        (Launched, 1_092),
        (Served, 1_188),
        (Answered, 1_380),
        (Read, 1_764),
    ];

    /// Every part is its own two marks' distance, and the parts sum to the time from the last round's end to this
    /// one's. Mutant: `plan` taken from the last walk (`launch - queued`) counts the wait for the ids twice: the sum is
    /// 12 over.
    #[test]
    fn a_rounds_parts_are_its_marks_distances_and_sum_to_its_wall() {
        let (walks, t) = split(Some(900), 1_000, &ROUND, 2_532).expect("a round");
        assert_eq!(walks, 2);
        assert_eq!(
            t,
            HostTimes {
                turn: Some(100),
                propose: 1,
                queue: 7,
                draft_wait: 12,
                plan: 24,
                launch: 48,
                serve: 96,
                answer: 192,
                read_wait: 384,
                keep: 768,
            }
        );
        assert_eq!(t.wall(), 2_532 - 900);
    }

    /// With no round just before it a round has no `turn` and its parts sum to its own begin and end; with no chain
    /// marked the time before the launch is `plan` whole.
    #[test]
    fn a_first_round_has_no_turn_and_an_unmarked_draft_is_in_plan() {
        let (_, t) = split(None, 1_000, &ROUND, 2_532).expect("a round");
        assert_eq!((t.turn, t.wall()), (None, 1_532));
        let (walks, t) = split(Some(900), 1_000, &ROUND[4..], 2_532).expect("a round");
        assert_eq!((walks, t.plan, t.propose, t.draft_wait), (0, 44, 0, 0));
        assert_eq!(t.wall(), 1_632);
    }

    /// A block draft's time is its own and not the plan's: its launches in `queue`, the wait for its ids in
    /// `draft_wait`, and `plan` the ids to the verify alone. It has no walk, and the card's split, whose events are the
    /// verify's two, holds. Mutant: the block's arm of `split` taken out answers no round at all; one that drops its
    /// marks (`(0, [begin; 3])`) gives `plan` the whole 44.
    #[test]
    fn a_block_drafts_time_is_not_the_plans() {
        let block = [(Block, 1_001), (Queued, 1_008), (Drafted, 1_020)];
        let marks = [&block[..], &ROUND[4..]].concat();
        let (walks, t) = split(Some(900), 1_000, &marks, 2_532).expect("a round");
        assert_eq!(walks, 0);
        assert_eq!(
            (t.propose, t.queue, t.draft_wait, t.plan),
            (1, 7, 12, 24),
            "{t:?}"
        );
        assert_eq!(t.wall(), 1_632);
        assert_eq!(marks.iter().filter(|m| m.0.on_card()).count(), 2);
        assert!(CardTimes::of(walks, Some(1.0), &[5.0]).is_some());
    }

    /// Marks that are not one chain and one verify are no round: a plain step's (nothing read as a verify), a chain
    /// with no verify, two verifies, a chain that read nothing back, no mark at all. Mutant: a `split` that takes the
    /// first five marks from the launch on (`verify.get(..5)`) answers for two verifies.
    #[test]
    fn marks_of_another_shape_are_no_round() {
        let no = |m: &[(Mark, u64)]| assert_eq!(split(None, 0, m, 9_999), None, "{m:?}");
        no(&[]);
        no(&ROUND[4..7]);
        no(&ROUND[..4]);
        no(&[&ROUND[..], &ROUND[4..]].concat());
        no(&[&ROUND[..3], &ROUND[4..]].concat());
        no(&[&ROUND[..1], &ROUND[3..]].concat());
        no(&[&ROUND[..4], &ROUND[..]].concat());
        let block = [(Block, 1_001), (Queued, 1_008), (Drafted, 1_020)];
        no(&[&block[..2], &ROUND[4..]].concat());
        no(&[&block[1..], &ROUND[4..]].concat());
        no(&[&block[..], &ROUND[..]].concat());
    }

    /// The card's parts of a round are its event spans by place, the gap before a chain's first walk or, with no chain,
    /// before the verify; another number of spans is no round. Mutant: `drafts.len() <= walks` takes a round short of
    /// a walk.
    #[test]
    fn the_cards_parts_are_the_spans_by_place() {
        let marked = ROUND.iter().filter(|m| m.0.on_card()).count();
        assert_eq!(marked, 5, "a chain's start, two walks, the verify's ends");
        assert!(marked <= CARD_MARKS);
        assert_eq!(
            CardTimes::of(2, Some(1.0), &[2.0, 3.0, 4.0, 5.0]),
            Some(CardTimes {
                to_draft: Some(1.0),
                drafts: vec![2.0, 3.0],
                to_verify: Some(4.0),
                verify: 5.0,
            })
        );
        assert_eq!(
            CardTimes::of(0, Some(1.0), &[5.0]),
            Some(CardTimes {
                to_draft: None,
                drafts: vec![],
                to_verify: Some(1.0),
                verify: 5.0,
            })
        );
        for (walks, spans) in [(2, 3), (2, 5), (0, 2), (1, 1), (0, 0)] {
            assert_eq!(
                CardTimes::of(walks, None, &vec![1.0; spans]),
                None,
                "{walks} {spans}"
            );
        }
    }
}
