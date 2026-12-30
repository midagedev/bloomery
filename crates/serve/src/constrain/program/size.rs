//! What a program takes: the text its compile tokenises, read before it does,
//! and the bytes the built one holds.

use std::borrow::Cow;
use std::collections::HashSet;
use std::mem::{size_of, size_of_val};
use std::sync::Arc;

use super::{Constraint, Forced, Ids, Part, Program, Step};
use crate::constrain::set::Names;

/// The bytes of text a watched program of `parts` tokenises, no more than it
/// does: each text once, however many places write it
/// ([`super::Env::texts`]). Counting stops past `most`.
pub(super) fn tokenised(parts: &[Part], most: usize) -> usize {
    let mut texts = Texts {
        most,
        ..Texts::default()
    };
    texts.add(parts);
    texts.bytes
}

#[derive(Default)]
struct Texts<'a> {
    seen: HashSet<Cow<'a, str>>,
    /// The [`Part::Run`]s read, by address.
    runs: HashSet<*const Part>,
    bytes: usize,
    most: usize,
}

impl<'a> Texts<'a> {
    fn add(&mut self, parts: &'a [Part]) {
        let mut text = Cow::Borrowed("");
        // A string's step may hold the start of the text after it, so that one
        // is not counted.
        let mut held = false;
        for part in parts {
            if self.bytes > self.most {
                return;
            }
            if let Part::Text(t) = part {
                if text.is_empty() {
                    text = Cow::Borrowed(t);
                } else {
                    text.to_mut().push_str(t);
                }
                continue;
            }
            self.text(std::mem::take(&mut text), held);
            held = matches!(part, Part::Free { .. } | Part::Name { .. });
            match part {
                Part::Set(set) => {
                    for m in &set.members {
                        self.add(&m.parts);
                    }
                    self.add(set.other.as_deref().unwrap_or_default());
                }
                Part::Any(alts) => {
                    for a in alts.iter() {
                        self.add(a);
                    }
                }
                Part::Pick(alts) => {
                    for a in alts.iter() {
                        self.add(&a.then);
                    }
                }
                Part::Rep { close, more } => {
                    self.add(close);
                    self.add(more);
                }
                Part::Run(run) => {
                    if self.runs.insert(run.as_ptr()) {
                        self.add(run);
                    }
                }
                // No watched call writes a list; the rest hold no text.
                Part::List { .. }
                | Part::Text(_)
                | Part::Free { .. }
                | Part::Name { .. }
                | Part::Num { .. }
                | Part::Space
                | Part::Rule { .. } => {}
            }
        }
        self.text(text, held);
    }

    fn text(&mut self, text: Cow<'a, str>, held: bool) {
        if !held && !self.seen.contains(&text) {
            self.bytes += text.len();
            self.seen.insert(text);
        }
    }
}

impl Constraint {
    /// The bytes its programs hold, each once however many places share it. The
    /// automata of its strings are the vocabulary's.
    pub(crate) fn bytes(&self) -> usize {
        let mut held = Held::default();
        let first = self.waiting_for_call.iter().map(|w| &w.prog);
        for prog in first.chain([&self.prog]).chain(self.rules.iter()) {
            held.open(prog);
        }
        while let Some(prog) = held.open.pop() {
            held.bytes += size_of_val(&*prog.steps);
            for step in &prog.steps {
                held.step(step);
            }
        }
        held.bytes + size_of_val(&*self.close)
    }
}

/// The two counts an [`Arc`] holds beside its value.
const COUNTS: usize = 2 * size_of::<usize>();

#[derive(Default)]
struct Held<'a> {
    /// What is counted or waits in `open`, by address.
    seen: HashSet<*const ()>,
    open: Vec<&'a Program>,
    bytes: usize,
}

impl<'a> Held<'a> {
    /// Whether `shared` is met for the first time; its own bytes are counted then.
    fn first<T>(&mut self, shared: &Arc<T>) -> bool {
        let first = self.seen.insert(Arc::as_ptr(shared).cast());
        if first {
            self.bytes += COUNTS + size_of::<T>();
        }
        first
    }

    fn open(&mut self, prog: &'a Arc<Program>) {
        if self.first(prog) {
            self.open.push(prog);
        }
    }

    fn ids(&mut self, ids: &Ids) {
        self.bytes += COUNTS + size_of_val(&*ids.ids);
    }

    fn forced(&mut self, f: &Forced) {
        self.bytes += f.text.capacity() + size_of_val(&*f.tags);
        self.bytes += f.rests.capacity() * size_of::<(usize, Ids)>();
        self.ids(&f.ids);
        for (_, ids) in f.rests.iter() {
            self.ids(ids);
        }
    }

    fn step(&mut self, step: &'a Step) {
        match step {
            Step::Forced(f) => {
                if self.first(f) {
                    self.forced(f);
                }
            }
            Step::Pick(trie) => {
                self.bytes += size_of_val(&**trie) + size_of_val(&*trie.nodes);
                let kids = trie.nodes.iter().map(|n| size_of_val(&*n.kids));
                self.bytes += kids.sum::<usize>() + size_of_val(&*trie.subs);
                let labels = trie.labels.iter().map(|l| l.capacity() + size_of_val(l));
                self.bytes += labels.sum::<usize>();
                for p in trie.subs.iter().flatten() {
                    self.open(p);
                }
            }
            Step::Word(words) => {
                self.bytes += size_of_val(&*words.0);
                self.bytes += words.0.iter().map(|w| w.len()).sum::<usize>();
            }
            Step::Free(f) => {
                if let Some(names) = &f.names
                    && self.first::<Names>(names)
                {
                    self.bytes += names.bytes();
                }
            }
            Step::Set(set) => {
                self.bytes += size_of_val(&*set.members);
                for (p, _) in set.members.iter() {
                    self.open(p);
                }
                for p in [&set.other, &set.sep, &set.none].into_iter().flatten() {
                    self.open(p);
                }
            }
            Step::Fork { progs, .. } => {
                self.bytes += size_of_val(&**progs);
                for p in progs.iter() {
                    self.open(p);
                }
            }
            Step::Rep { close, more } => {
                self.open(close);
                self.open(more);
            }
            Step::Sub(p) => self.open(p),
            Step::Num(_) | Step::Space | Step::Rule(_) => {}
        }
    }
}
