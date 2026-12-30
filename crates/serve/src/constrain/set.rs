//! An object's members in any order, as a watched call writes them.
//!
//! A model names a call's arguments in the order its user did, which need not be
//! the schema's. A program that took them in the schema's order alone would let
//! a name be written only where its turn is: past it, the name is masked, and
//! the pick goes to the names that are left, so a value meant for `offset` is
//! written under `pages`. A [`Set`] holds each member once, and the walk carries
//! which of them it has written ([`Written`]): a member written is no option any
//! more, the others all are, and the set ends only once every required one is
//! there.
//!
//! What stands between two members, and an undeclared one:
//!
//! - A name the object does not declare is written where its schema admits one
//!   ([`Set::other`]), and is held to be that: the text of a declared name, or of
//!   one the call has written, does not end it ([`Names`]). So a declared value
//!   is always written as its own schema says, and no name twice. A name is
//!   compared whole, not a token at a time: a vocabulary may cut its characters.
//!   A declared name in another of JSON's spellings, with an escape in it, is that
//!   member's all the same ([`Names::respelt`]).
//! - JSON's whitespace ([`Blank`]) is the model's own, a pretty-printed object
//!   as much as a compact one, up to a bound a model that would go on for ever
//!   ends at.

use std::sync::Arc;

use super::Part;

/// The members of one object.
#[derive(Clone, Debug)]
pub(crate) struct Set {
    /// The members the object declares, each at most once.
    pub members: Vec<Member>,
    /// A member it does not declare, any number of them: a [`Part::Name`] after
    /// one text, then its value.
    pub other: Option<Vec<Part>>,
    /// What stands between two members, whitespace after it, empty for nothing.
    pub sep: &'static str,
    /// What an object of no member writes, empty for nothing.
    pub none: &'static str,
}

/// One declared member.
#[derive(Clone, Debug)]
pub(crate) struct Member {
    /// Its name and value, from the name's first character on.
    pub parts: Vec<Part>,
    /// Whether the set ends only once it is written.
    pub required: bool,
}

/// What the name of an undeclared member may not be.
#[derive(Debug)]
pub(crate) struct Names {
    /// Ascending.
    declared: Box<[Box<str>]>,
    /// Whether the name is the body of a JSON string, else the text as it is
    /// between a chat format's tags.
    json: bool,
}

impl Names {
    /// The names beside `declared`, written as a JSON string (`json`) or raw.
    pub(crate) fn beside<'a>(declared: impl IntoIterator<Item = &'a str>, json: bool) -> Names {
        let mut declared: Vec<Box<str>> = declared.into_iter().map(Box::from).collect();
        declared.sort_unstable();
        Names {
            declared: declared.into(),
            json,
        }
    }

    /// The bytes of the declared names.
    pub(super) fn bytes(&self) -> usize {
        let texts = self.declared.iter().map(|n| n.len()).sum::<usize>();
        size_of_val(&*self.declared) + texts
    }

    /// The name the bytes `said` spell, as the reader of the reply sees it: whole,
    /// however the tokens cut its characters. `None` where they are no name.
    fn spelt(&self, said: &[u8]) -> Option<Box<str>> {
        let text = String::from_utf8_lossy(said);
        if self.json {
            let name = serde_json::from_str::<String>(&format!("\"{text}\"")).ok()?;
            return Some(name.into());
        }
        Some(text.into())
    }

    /// The name the bytes `said` spell, where an undeclared member may have it
    /// beside those `written` holds: one the call has written is a second value for
    /// it, which the scans refuse or drop the first for, and between tags a name of
    /// no character is none.
    pub(super) fn read(&self, said: &[u8], written: Option<&Written>) -> Option<Box<str>> {
        let name = self.spelt(said)?;
        let free = self.declared.binary_search(&name).is_err()
            && !written.is_some_and(|w| w.names.contains(&name))
            && (self.json || !name.is_empty());
        free.then_some(name)
    }

    /// The declared name the bytes `said` spell, where JSON has more than one
    /// spelling of it: an escape in it, or a `<`, which the program writes as one.
    pub(super) fn respelt(&self, said: &[u8]) -> Option<Box<str>> {
        if !self.json || !said.iter().any(|b| b"\\<".contains(b)) {
            return None;
        }
        let name = self.spelt(said)?;
        self.declared.binary_search(&name).is_ok().then_some(name)
    }
}

/// The members of a [`Set`] written so far.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Written {
    /// A bit for each declared member.
    members: Box<[u64]>,
    /// The undeclared ones' names.
    names: Vec<Box<str>>,
    /// Whether the text between two members was written last: a member follows.
    due: bool,
}

impl Written {
    /// Whether declared member `i` is written.
    pub(super) fn has(&self, i: usize) -> bool {
        self.members
            .get(i / 64)
            .is_some_and(|w| w >> (i % 64) & 1 == 1)
    }

    pub(super) fn due(&self) -> bool {
        self.due
    }

    /// `was` and declared member `i`.
    pub(super) fn with(was: Option<&Written>, i: usize) -> Arc<Written> {
        let mut now = Written::begun(was);
        let mut members = now.members.into_vec();
        if members.len() <= i / 64 {
            members.resize(i / 64 + 1, 0);
        }
        members[i / 64] |= 1 << (i % 64);
        now.members = members.into();
        Arc::new(now)
    }

    /// `was` and an undeclared member, its name still to come.
    pub(super) fn begun(was: Option<&Written>) -> Written {
        Written {
            due: false,
            ..was.cloned().unwrap_or_default()
        }
    }

    /// This and the name of the undeclared member being written.
    pub(super) fn named(&self, name: Box<str>) -> Arc<Written> {
        let mut now = self.clone();
        now.names.push(name);
        Arc::new(now)
    }

    /// This past the text between two members.
    pub(super) fn separated(&self) -> Arc<Written> {
        Arc::new(Written {
            due: true,
            ..self.clone()
        })
    }
}

/// The most characters of whitespace one place of a watched call's JSON takes:
/// a line feed and the indent of a value 60 levels down, four spaces a level. A
/// model held back from what it would write next writes no more than these.
pub(super) const BLANKS_MAX: usize = 242;

/// Where a run of JSON whitespace stands: its characters, and whether one was a
/// line feed, after which no second one comes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Blank {
    pub chars: usize,
    pub line: bool,
}

impl Blank {
    /// Where the run stands after the whitespace `text` begins with, and the
    /// bytes of it.
    pub(super) fn run(mut self, text: &[u8]) -> (Blank, usize) {
        for (at, &b) in text.iter().enumerate() {
            let on = match b {
                b' ' | b'\t' | b'\r' => true,
                b'\n' => !self.line,
                _ => false,
            };
            if !on || self.chars == BLANKS_MAX {
                return (self, at);
            }
            self.chars += 1;
            self.line |= b == b'\n';
        }
        (self, text.len())
    }

    /// Whether `b` is JSON whitespace.
    pub(super) fn is(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }
}
