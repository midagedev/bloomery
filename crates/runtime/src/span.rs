//! Which pages of the card's expert stacks a long prompt borrows, and where each lies in the span it writes through.
//!
//! The span maps the lent pages a second time, side by side. A mapping call costs the driver tens of microseconds a page,
//! with the card idle, so a page keeps its place while the slots come and go under a growing K/V ([`Places`]): what a call
//! maps is what moved. The card's half is `gpu::host::bulk`'s `Loan`.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// The bytes of a part of `slots` slots of `per` bytes whose whole pages a call may borrow: from
/// the first page past the lower half of the slots, rounded up, to the end of the last slot.
#[must_use]
pub fn tail_bytes(slots: u32, per: usize, page: usize) -> (usize, usize) {
    let n = slots as usize;
    ((n.div_ceil(2) * per).next_multiple_of(page), n * per)
}

/// The bytes of the pages [`tail_bytes`] spans.
#[must_use]
pub fn tail_room(slots: u32, per: usize, page: usize) -> usize {
    let (from, to) = tail_bytes(slots, per, page);
    to.next_multiple_of(page).saturating_sub(from)
}

/// A page of a lender's stacks: the lender, the part, and the page of that part's stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TailPage {
    pub lender: usize,
    pub part: usize,
    pub page: usize,
}

/// A part of a lender's stacks: the slots it holds now, those it is made for, and a slot's bytes.
#[derive(Clone, Copy, Debug)]
pub struct PartOf {
    pub lender: usize,
    pub part: usize,
    pub slots: u32,
    pub cap: u32,
    pub per: usize,
}

/// The pages `parts` lend ([`tail_bytes`]), topmost slots first.
#[must_use]
pub fn tail_pages(parts: impl Iterator<Item = PartOf>, page: usize) -> Vec<TailPage> {
    pages_by_depth(parts, page, |p| tail_bytes(p.slots, p.per, page))
}

/// The pages wholly past the slots `parts` hold, which their stacks gave up, topmost slots first.
#[must_use]
pub fn past_pages(parts: impl Iterator<Item = PartOf>, page: usize) -> Vec<TailPage> {
    pages_by_depth(parts, page, |p| {
        let from = (p.slots as usize * p.per).next_multiple_of(page);
        (from, p.cap as usize * p.per)
    })
}

/// The pages that start in the bytes `span` names of each part, by how far their first slot lies from the
/// top of the slots the part is made for: an order no slot that goes or comes back changes. Those of the
/// lower half, which a part lends only while it holds fewer slots, come behind all others.
fn pages_by_depth(
    parts: impl Iterator<Item = PartOf>,
    page: usize,
    span: impl Fn(&PartOf) -> (usize, usize),
) -> Vec<TailPage> {
    let mut pages = Vec::new();
    for p in parts {
        let (from, to) = span(&p);
        pages.extend((from / page..to.div_ceil(page)).map(|i| {
            let first = (i * page / p.per) as u32;
            let (lender, part) = (p.lender, p.part);
            let at = TailPage {
                lender,
                part,
                page: i,
            };
            ((first < p.cap.div_ceil(2), p.cap - first), at)
        }));
    }
    pages.sort_unstable();
    pages.into_iter().map(|(_, p)| p).collect()
}

/// Where the lenders' pages lie in the span, a place each, for as long as the span stands.
///
/// The pages the slots lend come topmost slots first, and ahead of them the pages past those slots, which a
/// K/V holds: every layer gives the K/V the same count of its top slots and takes them back together, so what
/// leaves is the first places there are and what comes back takes its own places again. A call borrows one run
/// of places, from the first page lent now on.
#[derive(Debug, Default)]
pub struct Places {
    at: Vec<TailPage>,
    of: HashMap<TailPage, usize>,
    run: Range<usize>,
}

impl Places {
    /// A span laid out anew: the pages `past` the slots, then those of `lent`, the first `ask` of which are
    /// the run.
    #[must_use]
    pub fn over(past: Vec<TailPage>, lent: &[TailPage], ask: usize) -> Places {
        let from = past.len();
        let mut at = past;
        at.extend_from_slice(lent);
        Places {
            of: at.iter().zip(0..).map(|(&p, i)| (p, i)).collect(),
            at,
            run: from..from + ask.min(lent.len()),
        }
    }

    /// Make the run `ask` pages of `lent`, the pages the slots lend now, topmost slots first; all of them
    /// where they are fewer. Pages with no place take the next ones behind the last. `false`, nothing
    /// changed, where no run of places holds them: the layers lend other counts of slots than they did.
    pub fn fit(&mut self, lent: &[TailPage], ask: usize) -> bool {
        let ask = ask.min(lent.len());
        let now: HashSet<TailPage> = lent.iter().copied().collect();
        let first = self.at.iter().position(|p| now.contains(p));
        let from = first.unwrap_or(self.at.len());
        let placed = (self.at[from..].iter().take(ask))
            .take_while(|p| now.contains(p))
            .count();
        if placed < ask {
            if from + placed < self.at.len() {
                return false;
            }
            for &p in lent {
                if self.at.len() == from + ask {
                    break;
                }
                let next = self.at.len();
                if *self.of.entry(p).or_insert(next) == next {
                    self.at.push(p);
                }
            }
        }
        self.run = from..from + ask;
        true
    }

    /// The places the last fit found for a call.
    #[must_use]
    pub fn run(&self) -> Range<usize> {
        self.run.clone()
    }

    /// The pages at the places `run`, which lie inside the span.
    #[must_use]
    pub fn pages(&self, run: Range<usize>) -> &[TailPage] {
        &self.at[run]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::panic::catch_unwind;

    use super::*;

    const TOY_PAGE: usize = 4;
    /// The bytes of a slot of each part of each toy lender.
    const TOY_PARTS: [&[usize]; 3] = [&[3, 2], &[5], &[7, 1]];

    /// The stacks, the span over them and the mappings of it, as the card's loan and its
    /// stacks' releases leave them: a number stands for a page's memory.
    struct Toy {
        caps: [u32; 3],
        slots: [u32; 3],
        memory: HashMap<TailPage, u32>,
        made: u32,
        places: Places,
        mapped: BTreeMap<usize, u32>,
        anew: usize,
        /// The counts of slots all lenders lacked at once, and whether they ever lacked other ones.
        lacked: HashSet<u32>,
        apart: bool,
    }

    #[derive(Clone, Copy, Debug)]
    enum Goes {
        /// A K/V takes as many of the top slots of every lender.
        Take(u32),
        /// The same, failed behind the first lender.
        TakeFirst,
        /// A reset gives every slot back.
        Back,
        /// A call asks for a span of this many pages.
        Ask(usize),
    }

    impl Toy {
        fn new(caps: [u32; 3]) -> Toy {
            let mut toy = Toy {
                caps,
                slots: [0; 3],
                memory: HashMap::new(),
                made: 0,
                places: Places::default(),
                mapped: BTreeMap::new(),
                anew: 0,
                lacked: HashSet::new(),
                apart: false,
            };
            toy.hold(caps);
            toy
        }

        fn parts(&self) -> Vec<PartOf> {
            let of = |lender: usize| {
                (TOY_PARTS[lender].iter().enumerate()).map(move |(part, &per)| (lender, part, per))
            };
            (0..3)
                .flat_map(of)
                .map(|(lender, part, per)| PartOf {
                    lender,
                    part,
                    slots: self.slots[lender],
                    cap: self.caps[lender],
                    per,
                })
                .collect()
        }

        /// The stacks hold `slots`: a page past them is out of the span and freed, one that comes back has
        /// other memory.
        fn hold(&mut self, slots: [u32; 3]) {
            self.slots = slots;
            let past: HashSet<TailPage> = past_pages(self.parts().into_iter(), TOY_PAGE)
                .into_iter()
                .collect();
            for p in self.parts() {
                for page in 0..(p.cap as usize * p.per).div_ceil(TOY_PAGE) {
                    let (lender, part) = (p.lender, p.part);
                    let at = TailPage { lender, part, page };
                    if past.contains(&at) {
                        if let Some(gone) = self.memory.remove(&at) {
                            self.mapped.retain(|_, m| *m != gone);
                        }
                    } else if !self.memory.contains_key(&at) {
                        self.made += 1;
                        self.memory.insert(at, self.made);
                    }
                }
            }
        }

        fn run(&mut self, goes: Goes) {
            match goes {
                Goes::Take(k) => self.hold(self.slots.map(|s| s.saturating_sub(k))),
                Goes::TakeFirst => {
                    let [first, rest @ ..] = self.slots;
                    self.hold([first.saturating_sub(1), rest[0], rest[1]]);
                }
                Goes::Back => self.hold(self.caps),
                Goes::Ask(pages) => self.ask(pages),
            }
            let lacks: Vec<u32> = (self.caps.iter().zip(self.slots))
                .map(|(c, s)| c - s)
                .collect();
            self.apart |= lacks.iter().any(|&k| k != lacks[0]);
            if lacks[0] > 0 {
                self.lacked.insert(lacks[0]);
            }
        }

        fn ask(&mut self, pages: usize) {
            let lent = tail_pages(self.parts().into_iter(), TOY_PAGE);
            let ask = pages.min(lent.len());
            if self.anew == 0 || !self.places.fit(&lent, ask) {
                let past = past_pages(self.parts().into_iter(), TOY_PAGE);
                self.places = Places::over(past, &lent, ask);
                self.mapped.clear();
                self.anew += 1;
            }
            let run = self.places.run();
            for place in run.clone() {
                let memory = self.memory[&self.places.at[place]];
                self.mapped.entry(place).or_insert(memory);
            }

            assert_eq!(run.len(), ask, "all the slots lend, or what was asked");
            let borrowed: HashSet<TailPage> = self.places.at[run.clone()].iter().copied().collect();
            assert_eq!(borrowed.len(), ask, "a page at one place");
            let now: HashSet<TailPage> = lent.iter().copied().collect();
            assert!(borrowed.is_subset(&now), "a page no slot lends now");
            for place in run {
                let page = self.places.at[place];
                assert_eq!(
                    self.mapped[&place], self.memory[&page],
                    "{page:?} is its stack's page"
                );
            }
            for (i, p) in self.places.at.iter().enumerate() {
                assert_eq!(self.places.of[p], i, "a place a page");
            }
            // The layers lacked the same count of slots all along, and one count beside none or caps alike:
            // the span laid out first serves every call, from the topmost slot on.
            let alike = self.caps.iter().all(|&c| c == self.caps[0]);
            if !self.apart && (alike || self.lacked.len() < 2) {
                assert_eq!(self.anew, 1, "the span stands");
                assert_eq!(
                    lent.first().is_some_and(|p| borrowed.contains(p)),
                    ask > 0,
                    "the topmost slots first"
                );
            }
        }
    }

    /// Through every sequence of up to five of: a K/V that takes slots of every layer or fails behind the
    /// first, a reset that gives them back, and calls that ask for a little or all: the run a call gets is as
    /// long as it asked or all there is, of pages the slots lend now, each once and over its stack's own
    /// memory. Where the layers lack the same count of slots, no such sequence has the span laid out again.
    /// FAIL-first: a run that starts at the first place whatever left, one that goes on over a page no slot
    /// lends, and a layout without the pages past the slots.
    #[test]
    fn every_short_sequence_of_growth_and_calls_finds_its_pages() {
        let all = [
            Goes::Take(1),
            Goes::Take(2),
            Goes::TakeFirst,
            Goes::Back,
            Goes::Ask(3),
            Goes::Ask(usize::MAX),
        ];
        for caps in [[8, 8, 8], [8, 6, 9]] {
            let mut left = vec![Vec::new()];
            let mut ran = 0;
            while let Some(sequence) = left.pop() {
                let replayed = catch_unwind(|| {
                    let mut toy = Toy::new(caps);
                    for &goes in &sequence {
                        toy.run(goes);
                    }
                    toy.run(Goes::Ask(3));
                    toy.run(Goes::Ask(usize::MAX));
                });
                assert!(replayed.is_ok(), "caps {caps:?}, the sequence {sequence:?}");
                ran += 1;
                if sequence.len() < 5 {
                    left.extend(all.iter().map(|&e| [&sequence[..], &[e]].concat()));
                }
            }
            let n = all.len();
            assert_eq!(ran, (0..=5).map(|i| n.pow(i)).sum::<usize>());
        }
    }
}
