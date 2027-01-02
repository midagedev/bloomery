//! Which pages of the card's expert stacks a long prompt borrows, and where each lies in the span it writes through.
//!
//! The span maps the lent pages a second time, side by side. A mapping call costs the driver tens of microseconds a page,
//! with the card idle, so the span is laid out once a load and a page keeps its place while the slots come and go under a
//! growing K/V ([`Places`]): what a call maps is what moved. The card's half is `gpu::host::bulk`'s `Loan`.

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
    in_order(parts, page, |p| tail_bytes(p.slots, p.per, page))
}

/// The pages that start in the bytes `span` names of each part, in one order whatever slots the parts hold: by
/// how many of its slots a part lacks when it first lends the page (none for a page of its upper half), then by
/// how many it lacks when the page is gone, which puts the topmost slots first.
fn in_order(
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
            ((p.cap.saturating_sub(2 * first), p.cap - first), at)
        }));
    }
    pages.sort_unstable();
    pages.into_iter().map(|(_, p)| p).collect()
}

/// Where the lenders' pages lie in the span: a place for every page of their stacks, for as long as the loan
/// stands.
///
/// A call borrows one run of places, from the first page lent now on. While every layer lacks the same count of
/// slots, no more than half of any layer's, the pages lent now are neighbours and topmost slots first: a K/V
/// takes the first places there are, and what a reset gives back takes its own places again. Elsewhere (layers
/// that lack different counts, as a release that failed part way leaves them, or layers of different sizes that
/// lack more than half) the run has holes, places whose page no slot lends now, and a fit fills each with the
/// topmost page lent outside the run. Every other page keeps its place, so the span is never laid out again.
/// Behind a hole filled, a call that asks for less can borrow a deeper slot than it has to: more copies, the
/// same bits.
#[derive(Debug, Default)]
pub struct Places {
    at: Vec<TailPage>,
    of: HashMap<TailPage, usize>,
}

impl Places {
    /// A place for every page of `parts`, those they lend and those they do not.
    #[must_use]
    pub fn over(parts: impl Iterator<Item = PartOf>, page: usize) -> Places {
        let at = in_order(parts, page, |p| (0, p.cap as usize * p.per));
        let of = at.iter().zip(0..).map(|(&p, i)| (p, i)).collect();
        Places { at, of }
    }

    /// The run of places for a call that asks for `ask` pages of `lent`, the pages the slots lend now, topmost
    /// slots first: `ask` places, or as many as there are pages, each of a page lent now. The pages that take a
    /// hole change places with the pages that leave it.
    pub fn fit(&mut self, lent: &[TailPage], ask: usize) -> Range<usize> {
        let now: HashSet<TailPage> = lent.iter().copied().collect();
        let from = (self.at.iter().position(|p| now.contains(p))).unwrap_or(0);
        // No page lent now lies ahead of the run, so they all fit behind its start.
        let run = from..from + ask.min(lent.len());
        let holes: Vec<usize> = (run.clone())
            .filter(|&i| !now.contains(&self.at[i]))
            .collect();
        // At least one a hole: the run is no longer than the pages lent now.
        let outside: Vec<usize> = (lent.iter().map(|p| self.of[p]))
            .filter(|i| !run.contains(i))
            .collect();
        for (hole, lent) in holes.into_iter().zip(outside) {
            self.at.swap(hole, lent);
            for i in [hole, lent] {
                self.of.insert(self.at[i], i);
            }
        }
        run
    }

    /// The pages at the places `run`, which lie inside the span.
    #[must_use]
    pub fn pages(&self, run: Range<usize>) -> &[TailPage] {
        &self.at[run]
    }

    /// How many places there are: one for every page.
    #[must_use]
    pub fn count(&self) -> usize {
        self.at.len()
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
        /// What the last ask mapped, and how many of those pages had lain elsewhere in the span.
        laid: usize,
        moved: usize,
        /// Whether all layers lacked the same count of slots so far, and the most they lacked.
        together: bool,
        most: u32,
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
                laid: 0,
                moved: 0,
                together: true,
                most: 0,
            };
            toy.places = Places::over(toy.parts().into_iter(), TOY_PAGE);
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
            for p in self.parts() {
                let held = (p.slots as usize * p.per).div_ceil(TOY_PAGE);
                for page in 0..(p.cap as usize * p.per).div_ceil(TOY_PAGE) {
                    let (lender, part) = (p.lender, p.part);
                    let at = TailPage { lender, part, page };
                    if page >= held {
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
            self.together &= lacks.iter().all(|&k| k == lacks[0]);
            self.most = self.most.max(lacks.into_iter().max().unwrap_or(0));
        }

        fn ask(&mut self, pages: usize) {
            let lent = tail_pages(self.parts().into_iter(), TOY_PAGE);
            let now: HashSet<TailPage> = lent.iter().copied().collect();
            let ask = pages.min(lent.len());
            let before = self.places.at.clone();
            let run = self.places.fit(&lent, ask);

            assert_eq!(run.len(), ask, "all the slots lend, or what was asked");
            let borrowed: HashSet<TailPage> =
                self.places.pages(run.clone()).iter().copied().collect();
            assert_eq!(borrowed.len(), ask, "a page at one place");
            assert!(borrowed.is_subset(&now), "a page no slot lends now");
            for i in run.clone().filter(|&i| now.contains(&before[i])) {
                assert_eq!(self.places.at[i], before[i], "a page lent now moved");
            }
            for (i, p) in self.places.at.iter().enumerate() {
                assert_eq!(self.places.of[p], i, "a place a page");
            }

            // As the card's `Lease::hold` has it.
            (self.laid, self.moved) = (0, 0);
            for place in run.clone() {
                let memory = self.memory[&self.places.at[place]];
                if self.mapped.get(&place) != Some(&memory) {
                    let mapped = self.mapped.len();
                    self.mapped.retain(|_, m| *m != memory);
                    self.moved += mapped - self.mapped.len();
                    self.mapped.insert(place, memory);
                    self.laid += 1;
                }
            }

            // No hole: nothing moves, and the call borrows the topmost slots.
            let alike = self.caps.iter().all(|&c| c == self.caps[0]);
            if self.together && (alike || self.caps.iter().all(|c| 2 * self.most <= *c)) {
                assert!(before == self.places.at, "every page at its place");
                let topmost = self.places.pages(run) == &lent[..ask];
                assert!(topmost, "the topmost slots first");
            }
        }
    }

    /// Through every sequence of up to five of: a K/V that takes slots of every layer or fails behind the
    /// first, a reset that gives them back, and calls that ask for a little or all: the run a call gets is as
    /// long as it asked or all there is, of pages the slots lend now, each once, and a page lent now that lies
    /// in the run stays where it lies, whatever counts of slots the layers lack. Where they lack the same count,
    /// and it is no more than half of any layer's or the layers are of one size, no page ever changes its place.
    /// FAIL-first: a run that starts at the first place whatever left, holes no page fills, pages in the order
    /// of their depth alone, and a page that takes a hole and keeps its old place on the record.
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

    /// Layers of 8, 6 and 9 slots that lack two each at one call and one each at the next lend pages of their
    /// lower halves at the first that they do not lend at the second. The second call maps the pages that came
    /// back and no other: nothing moves.
    #[test]
    fn layers_of_other_sizes_that_lack_one_count_then_another_keep_their_pages() {
        let mut toy = Toy::new([8, 6, 9]);
        let held = |toy: &Toy| toy.memory.len();
        let all = held(&toy);
        toy.run(Goes::Take(2));
        let gone = all - held(&toy);
        toy.run(Goes::Ask(usize::MAX));
        let first = toy.laid;
        toy.run(Goes::Back);
        toy.run(Goes::Take(1));
        let back = held(&toy) - (all - gone);
        toy.run(Goes::Ask(usize::MAX));
        assert!(0 < back && back < gone, "{back} of {gone} came back");
        assert_eq!((toy.laid, toy.moved), (back, 0), "after {first} at first");
    }

    /// A layer that lacks two slots beside two that lack none: its pages leave holes among theirs, which pages
    /// from behind the run fill, and no page the stacks hold leaves the span. Each call maps less than the first
    /// one did, behind the reset too.
    #[test]
    fn holes_are_filled_where_they_are() {
        let mut toy = Toy::new([8, 8, 8]);
        toy.run(Goes::Ask(usize::MAX));
        let all = toy.laid;
        for _ in 0..2 {
            toy.run(Goes::TakeFirst);
        }
        let held: HashSet<u32> = toy.mapped.values().copied().collect();
        toy.run(Goes::Ask(usize::MAX));
        let stood = toy.mapped.values().filter(|m| held.contains(m)).count();
        assert_eq!(stood, held.len(), "a page the stacks hold left the span");
        assert!(0 < toy.laid && toy.laid < all, "{} of {all}", toy.laid);
        toy.run(Goes::Back);
        toy.run(Goes::Ask(usize::MAX));
        assert!(0 < toy.laid && toy.laid < all, "{} of {all}", toy.laid);
    }
}
