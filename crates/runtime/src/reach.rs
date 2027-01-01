//! Which rows of the vocabulary a block draft's head scores. The head reads every row it scores, and a tokenizer numbers its
//! pieces in the order it learnt them, so text in the languages it learnt most of keeps to the first ids: over those rows
//! alone the head proposes nearly what the whole head does. What such a list lacks comes from two places. A rare word the
//! context holds is soon drafted again, so a list read through a map ends in [`TAIL`] ids the context took and the list
//! lacked, the one that came in first going out for the next. Text
//! of a script the list lacks (Korean or Chinese past the first ids) lacks a good part of its ids whatever the tail holds:
//! [`Reach::pick`] sends it to a list that has them, or to the whole head where none does.
//!
//! A head of lists alone ([`Reach::nested`]) has each list hold the one before it: the shortest one that does not lack the
//! text, else the longest. Several texts may share one head: its tails are everybody's, what a text's last ids lacked is its
//! own ([`Text`], exchanged by [`Reach::swap`]).
//!
//! The target verifies every proposal, so the rows move only how many ids are kept, never an id.

use std::collections::{BTreeSet, HashMap};

/// Rows of the leading list: the vocabulary's first ids.
pub const LEADING: usize = 98_304;

/// Rows at a list's end for ids the context took and the list lacks.
pub const TAIL: usize = 1_024;

/// Ids a list lacks, among the last 64, from which the text is another list's.
const LACKS: u32 = 8;

/// The rows one head pass scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// Every id of the vocabulary.
    Whole,
    /// The list of this index.
    List(usize),
}

/// A word of a list's row map to write before the next pass over it: row `row` names `id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    pub list: usize,
    pub row: usize,
    pub id: u32,
}

/// One list: its rows' ids, the last `tail` of them replaced as the context goes on.
#[derive(Clone, Debug)]
struct List {
    /// The rows the list keeps, one bit an id.
    kept: Vec<u64>,
    rows: Vec<u32>,
    /// The first row of the tail, and the tail's next to replace.
    tail: usize,
    next: usize,
    at: HashMap<u32, usize>,
}

impl List {
    /// `ids` and a tail of [`TAIL`] rows that starts as the lowest ids they lack.
    fn new(vocab: usize, ids: &[u32]) -> List {
        let mut kept = vec![0u64; vocab.div_ceil(64)];
        for &id in ids {
            kept[id as usize / 64] |= 1 << (id % 64);
        }
        let mut rows = ids.to_vec();
        let lacks = (0..vocab as u32).filter(|&id| kept[id as usize / 64] >> (id % 64) & 1 == 0);
        rows.extend(lacks.take(TAIL));
        let at = rows[ids.len()..]
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, ids.len() + i))
            .collect();
        List {
            kept,
            tail: ids.len(),
            next: ids.len(),
            rows,
            at,
        }
    }

    /// Whether the list keeps `id`, its tail aside.
    fn keeps(&self, id: u32) -> bool {
        let w = self.kept.get(id as usize / 64);
        w.is_some_and(|w| w >> (id % 64) & 1 == 1)
    }

    /// The context took `id`: the row that names it from here on, when the list lacked it.
    fn took(&mut self, id: u32) -> Option<usize> {
        if self.keeps(id) || self.at.contains_key(&id) {
            return None;
        }
        let row = self.next;
        self.at.remove(&std::mem::replace(&mut self.rows[row], id));
        self.at.insert(id, row);
        self.next = if row + 1 == self.rows.len() {
            self.tail
        } else {
            row + 1
        };
        Some(row)
    }
}

/// What one text's last ids say of each list: its last 64, a set bit for one the list lacked when the context took it. A
/// text of no id yet by default.
#[derive(Clone, Debug, Default)]
pub struct Text(Vec<u64>);

/// The lists of one draft's head and what the context's last ids say of each.
#[derive(Clone, Debug, Default)]
pub struct Reach {
    vocab: usize,
    lists: Vec<List>,
    /// Whether text every list lacks goes to the whole head; else the last list holds every other, and takes it.
    whole: bool,
    text: Text,
    /// The rows (list, row) that name another id than the last [`Reach::writes`] gave.
    moved: BTreeSet<(usize, usize)>,
}

impl Reach {
    fn over(vocab: usize, whole: bool) -> Reach {
        Reach {
            vocab,
            lists: Vec::new(),
            whole,
            text: Text::default(),
            moved: BTreeSet::new(),
        }
    }

    /// `lists` alone, with no whole head behind them: each ids of the vocabulary in ascending order, none twice, that hold
    /// every id of the list before, and leave [`TAIL`] of the vocabulary's out. `None` for any other, and for no list.
    #[must_use]
    pub fn nested(vocab: usize, lists: &[&[u32]]) -> Option<Reach> {
        let mut r = Reach::over(vocab, false);
        for &ids in lists {
            let fits = ids.windows(2).all(|w| w[0] < w[1])
                && ids.last().is_some_and(|&id| (id as usize) < vocab)
                && ids.len() + TAIL <= vocab;
            if !fits {
                return None;
            }
            let list = List::new(vocab, ids);
            let before = r.lists.last().map_or(&[][..], |l| &l.rows[..l.tail]);
            if !before.iter().all(|&id| list.keeps(id)) {
                return None;
            }
            r.lists.push(list);
        }
        (!r.lists.is_empty()).then_some(r)
    }

    /// The leading list for a head of `vocab` ids; no list, and every pass over the whole head, where the first ids are most
    /// of the vocabulary.
    #[must_use]
    pub fn new(vocab: usize) -> Reach {
        let mut r = Reach::over(vocab, true);
        if vocab >= LEADING + LEADING / 2 {
            let ids: Vec<u32> = (0..LEADING as u32).collect();
            r.lists.push(List::new(vocab, &ids));
        }
        r
    }

    /// Another list beside the leading one, for the text the leading one lacks: ids of the vocabulary in ascending order,
    /// none twice, short enough to save most of what the leading one does. `false`, and nothing done, for any other.
    #[must_use]
    pub fn add(&mut self, ids: &[u32]) -> bool {
        let fits = !self.lists.is_empty()
            && !ids.is_empty()
            && ids.len() <= LEADING
            && ids.windows(2).all(|w| w[0] < w[1])
            && ids.last().is_some_and(|&id| (id as usize) < self.vocab);
        if fits {
            self.lists.push(List::new(self.vocab, ids));
        }
        fits
    }

    /// Each list's rows as they stand, in the order of [`Rows::List`]'s index.
    pub fn lists(&self) -> impl ExactSizeIterator<Item = &[u32]> {
        self.lists.iter().map(|l| &l.rows[..])
    }

    /// The context took `ids`, in order; one past the vocabulary (a media row's placeholder) is no row of any list.
    pub fn took(&mut self, ids: &[u32]) {
        self.text.0.resize(self.lists.len(), 0);
        for (list, (l, lacked)) in self.lists.iter_mut().zip(&mut self.text.0).enumerate() {
            for &id in ids.iter().filter(|&&id| (id as usize) < self.vocab) {
                let row = l.took(id);
                *lacked = *lacked << 1 | u64::from(row.is_some());
                self.moved.extend(row.map(|row| (list, row)));
            }
        }
    }

    /// The context starts over: what it lacked is forgotten. The tails stay, rows like any other.
    pub fn restart(&mut self) {
        self.text = Text::default();
    }

    /// The live text's last ids exchanged with `other`'s, another text's over the same head.
    pub fn swap(&mut self, other: &mut Text) {
        std::mem::swap(&mut self.text, other);
    }

    /// The rows for the next pass: the leading list while it lacks under [`LACKS`] of the last 64 ids, else the list that
    /// lacks fewest, else, where that one lacks as many, the whole head. Of [`Reach::nested`]'s lists the first that lacks
    /// under [`LACKS`], else the last.
    #[must_use]
    pub fn pick(&self) -> Rows {
        let lacks = |i: usize| self.text.0.get(i).map_or(0, |w| w.count_ones());
        let n = self.lists.len();
        if !self.whole && n > 0 {
            return Rows::List((0..n).find(|&i| lacks(i) < LACKS).unwrap_or(n - 1));
        }
        match (0..n).min_by_key(|&i| (lacks(i), i)) {
            Some(_) if lacks(0) < LACKS => Rows::List(0),
            Some(i) if lacks(i) < LACKS => Rows::List(i),
            _ => Rows::Whole,
        }
    }

    /// The map words that changed since the last call, each row once with the id it names now.
    pub fn writes(&mut self) -> Vec<Write> {
        let moved = std::mem::take(&mut self.moved).into_iter();
        moved
            .map(|(list, row)| Write {
                list,
                row,
                id: self.lists[list].rows[row],
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{LACKS, LEADING, Reach, Rows, TAIL, Text, Write};

    const VOCAB: usize = 248_320;
    const HIGH: u32 = (LEADING + TAIL) as u32;

    /// Ids past the leading list and its first tail, each another one.
    fn high(from: u32, n: u32) -> Vec<u32> {
        (HIGH + from..HIGH + from + n).collect()
    }

    /// The leading list drafts until eight of the last 64 ids are ones it lacked, and again once one is 64 ids back.
    #[test]
    fn the_last_64_ids_pick_the_rows() {
        let mut r = Reach::new(VOCAB);
        assert_eq!(r.pick(), Rows::List(0), "a context of nothing");
        r.took(&high(0, LACKS - 1));
        assert_eq!(r.pick(), Rows::List(0));
        r.took(&high(100, 1));
        assert_eq!(r.pick(), Rows::Whole, "no other list to go to");
        r.took(&[5; 56]);
        assert_eq!(
            r.pick(),
            Rows::Whole,
            "the first of the eight is the 64th back"
        );
        r.took(&[5]);
        assert_eq!(r.pick(), Rows::List(0));
        r.took(&high(200, 64));
        r.restart();
        assert_eq!(r.pick(), Rows::List(0), "a new context");
    }

    /// An id the context took is a row of the list from then on: it is lacked once, and written once.
    #[test]
    fn a_taken_id_is_a_row() {
        let mut r = Reach::new(VOCAB);
        let id = HIGH + 77;
        r.took(&[id; 40]);
        assert_eq!(
            r.writes(),
            [Write {
                list: 0,
                row: LEADING,
                id
            }]
        );
        assert_eq!(r.lists().next().unwrap()[LEADING], id);
        assert_eq!(r.pick(), Rows::List(0));
        // The tail begins as the ids after the leading ones, and those are rows too.
        r.took(&[LEADING as u32 + 3]);
        assert!(r.writes().is_empty());
    }

    /// The tail holds the last ids it was given, and a row it gave away is lacked again; no list names an id twice.
    #[test]
    fn the_tail_goes_round() {
        let mut r = Reach::new(VOCAB);
        r.took(&high(0, TAIL as u32 + 1));
        // The first row was given away twice, and is written once, with the id it names now.
        let w = r.writes();
        assert_eq!(
            (w[0].row, w[0].id, w.len()),
            (LEADING, HIGH + TAIL as u32, TAIL)
        );
        let mut rows = r.lists().next().unwrap().to_vec();
        assert_eq!(rows.len(), LEADING + TAIL);
        rows.sort_unstable();
        rows.dedup();
        assert_eq!(rows.len(), LEADING + TAIL, "an id twice");
        r.took(&[HIGH]);
        assert_eq!(
            r.writes(),
            [Write {
                list: 0,
                row: LEADING + 1,
                id: HIGH
            }]
        );
    }

    /// Text the leading list lacks and another has goes to the other; text both lack to the whole head.
    #[test]
    fn a_second_list_takes_its_own_text() {
        let ids: Vec<u32> = (0..1_000).chain(200_000..240_000).collect();
        let mut r = Reach::new(VOCAB);
        assert!(r.add(&ids));
        assert_eq!(
            r.lists().map(<[u32]>::len).collect::<Vec<_>>(),
            [LEADING + TAIL, 41_000 + TAIL]
        );
        r.took(&(200_000..200_020).collect::<Vec<_>>());
        assert_eq!(r.pick(), Rows::List(1));
        assert!(
            r.writes().iter().all(|w| w.list == 0),
            "the second list has them"
        );
        r.took(&(150_000..150_020).collect::<Vec<_>>());
        assert_eq!(r.pick(), Rows::Whole);
        r.took(&[7; 64]);
        assert_eq!(r.pick(), Rows::List(0));
    }

    /// Lists with no whole head behind them: the first until it lacks eight of the last 64, then the next, and the last for
    /// text every one lacks; each text by its own ids.
    #[test]
    fn nested_lists_end_at_the_last() {
        let short: Vec<u32> = (0..40_000).collect();
        let long: Vec<u32> = (0..40_000).chain(200_000..230_000).collect();
        let mut r = Reach::nested(VOCAB, &[&short, &long]).unwrap();
        assert_eq!(
            r.lists().map(<[u32]>::len).collect::<Vec<_>>(),
            [40_000 + TAIL, 70_000 + TAIL]
        );
        assert_eq!(r.pick(), Rows::List(0), "a text of nothing");
        r.took(&(200_000..200_007).collect::<Vec<_>>());
        assert_eq!(r.pick(), Rows::List(0));
        r.took(&[200_007]);
        assert_eq!(r.pick(), Rows::List(1));
        // Only the short list gave rows away: the long one keeps those ids.
        assert!(r.writes().iter().all(|w| w.list == 0 && w.row >= 40_000));
        // An id it lacked is a row, so the text that repeats it comes back.
        r.took(&[200_003; 64]);
        assert_eq!(r.pick(), Rows::List(0));
        // No list has these, and the last one takes them.
        r.took(&(150_000..150_064).collect::<Vec<_>>());
        assert_eq!(r.pick(), Rows::List(1));
        let mut other = Text::default();
        r.swap(&mut other);
        assert_eq!(r.pick(), Rows::List(0), "another text");
        r.swap(&mut other);
        assert_eq!(r.pick(), Rows::List(1), "the first again");
        r.restart();
        assert_eq!(r.pick(), Rows::List(0), "a new context");
    }

    /// No head of lists that do not hold the one before, descend, leave the vocabulary or leave no room for a tail.
    #[test]
    fn nested_lists_hold_the_one_before() {
        let all: Vec<u32> = (0..3_000).collect();
        let of = |lists: &[&[u32]]| Reach::nested(3_000, lists).is_some();
        assert!(of(&[&[1, 5], &[1, 2, 5]]) && of(&[&all[..3_000 - TAIL]]));
        assert!(!of(&[]), "no list");
        let bad: [&[u32]; 5] = [&[], &[5, 1], &[1, 1], &[3_000], &all[..3_001 - TAIL]];
        for ids in bad {
            assert!(!of(&[ids]), "{:?}", &ids[..ids.len().min(3)]);
        }
        assert!(!of(&[&[1, 5], &[1, 2]]), "5 is not in the second");
    }

    /// No list for a vocabulary the first ids nearly cover, and none added that is not ascending, in it and short.
    #[test]
    fn lists_that_do_not_fit_are_left_out() {
        let mut none = Reach::new(LEADING + LEADING / 2 - 1);
        assert_eq!((none.lists().len(), none.pick()), (0, Rows::Whole));
        assert!(!none.add(&[1, 2]));
        let mut r = Reach::new(VOCAB);
        let long: Vec<u32> = (0..=LEADING as u32).collect();
        for bad in [&[][..], &[3, 3], &[4, 1], &[1, VOCAB as u32], &long] {
            assert!(!r.add(bad), "{:?}…", &bad[..bad.len().min(3)]);
        }
        assert_eq!(r.lists().len(), 1);
    }
}
