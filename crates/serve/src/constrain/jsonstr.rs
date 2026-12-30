//! What a free JSON string's body may hold, read as one automaton over bytes:
//! JSON's escapes, and inside a chat format's markup none of the format's tags.
//!
//! The body is any text with no raw `"`, no raw control character, and every
//! `\` the start of an escape: one of `" \ / b f n r t`, or `u` and four hex
//! digits, a high surrogate's followed by a low one's (the scans read a call's
//! JSON with serde_json, which refuses a lone surrogate). A token may end
//! inside an escape and the next one finish it: the state says how far the
//! escape stands, and the string closes only outside one.
//!
//! Inside markup ([`Style::JsonInMarkup`](super::Style)) the body also spells
//! none of the tags its format's scan reads there ([`Ends`]: the close and the
//! never tags alike), followed across tokens by an Aho–Corasick table over
//! bytes, as a raw value's tags are ([`super::raw`]). A `<` that begins no tag
//! is text like any other, so HTML and code come out whole. A tag must hold no
//! `"`: the body cannot spell one, and its close quote could complete it.
//!
//! A state is the escape's place and the tag table's: `esc * tags + tag`. Each
//! state's tokens are a bit set read once over the vocabulary (the plain
//! body's at bind, a tagged body's on first use, as [`super::raw::RawTags`]
//! reads its own); a step tests one bit per id and runs the picked token's
//! bytes to the next state.
//!
//! The string's opening quote ends the forced text before it, and a model's
//! own token often joins that text's last token and the body's first
//! characters (tekken's ` "<`, after `":`). [`JsonStr::joins`] names, for the
//! forced text's last id, the tokens that write it and go on into the body,
//! read once per id: the walk offers them beside that id, so the body's first
//! token is the model's own.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use super::Refusal;
use super::raw::Ends;
use super::vocab::{Bits, CHARS_CAP, Vocab};
use crate::api::relock;

/// Where an escape stands: the places of [`esc_next`].
const TEXT: u8 = 0;
/// After a `\`.
const SLASH: u8 = 1;
/// After `\u`, four hex digits to go.
const U4: u8 = 2;
const U3: u8 = 3;
const U2: u8 = 4;
const U1: u8 = 5;
/// After `\uD`, three to go: the next says whether it is a surrogate.
const D3: u8 = 6;
/// Inside a high surrogate's escape, two and one hex digits to go.
const HI2: u8 = 7;
const HI1: u8 = 8;
/// After a whole high surrogate: its low one's `\`, `u` and `D` to go.
const LO_SLASH: u8 = 9;
const LO_U: u8 = 10;
const LO_D: u8 = 11;
/// After the low surrogate's `\uD`: one of `c`–`f`, then two hex digits.
const LO3: u8 = 12;
const ESCS: usize = 13;

/// The escape's place after byte `b`, `None` where JSON has no string with it.
fn esc_next(e: u8, b: u8) -> Option<u8> {
    let hex = b.is_ascii_hexdigit();
    Some(match (e, b) {
        (TEXT, b'"') => return None,
        (TEXT, b'\\') => SLASH,
        (TEXT, b) if b < 0x20 => return None,
        (TEXT, _) => TEXT,
        (SLASH, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => TEXT,
        (SLASH, b'u') => U4,
        (U4, b'd' | b'D') => D3,
        (U4, _) if hex => U3,
        (U3, _) if hex => U2,
        (U2, _) if hex => U1,
        (U1, _) if hex => TEXT,
        (D3, b'0'..=b'7') => U2,
        (D3, b'8' | b'9' | b'a' | b'b' | b'A' | b'B') => HI2,
        (HI2, _) if hex => HI1,
        (HI1, _) if hex => LO_SLASH,
        (LO_SLASH, b'\\') => LO_U,
        (LO_U, b'u') => LO_D,
        (LO_D, b'd' | b'D') => LO3,
        (LO3, b'c'..=b'f' | b'C'..=b'F') => U2,
        _ => return None,
    })
}

/// The fewest characters a body at escape place `e` writes before it can
/// close.
fn esc_need(e: u8) -> usize {
    match e {
        TEXT => 0,
        SLASH | U1 => 1,
        U2 => 2,
        U3 | D3 | LO3 => 3,
        U4 | LO_D => 4,
        LO_U => 5,
        LO_SLASH => 6,
        HI1 => 7,
        HI2 => 8,
        _ => unreachable!("an escape place is below {ESCS}"),
    }
}

/// One state's tokens: those that leave the body text, and those of them that
/// leave it inside an escape.
type Read = (Arc<Bits>, Arc<Bits>);

/// A token that writes a forced id's text and goes on into the body: its id,
/// the body's state after it and the characters it adds to the string.
pub(crate) type Join = (u32, usize, usize);

/// A free JSON string's body over one vocabulary, for one set of tags.
pub(crate) struct JsonStr {
    /// The tag table's state after a byte: `next[tag * 256 + byte]`; one
    /// state, no tag, for a body in no markup.
    next: Vec<u16>,
    /// Whether a tag state is a whole tag.
    hit: Vec<bool>,
    /// Whether a byte past ASCII can move the tag table on from a state.
    wild: Vec<bool>,
    /// Each id's characters ([`Vocab`]'s count).
    chars: Arc<[u8]>,
    /// Each state's tokens, read on first use.
    read: Mutex<Vec<Option<Read>>>,
    /// The tokens that join a forced id and the body's start, by that id,
    /// read on first use.
    joins: Mutex<HashMap<u32, Arc<[Join]>>>,
}

impl std::fmt::Debug for JsonStr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsonStr")
            .field("tags", &self.hit.len())
            .finish_non_exhaustive()
    }
}

impl JsonStr {
    /// The body that spells none of `tags` (none for `None`), over a
    /// vocabulary whose ids have `chars` characters each.
    pub(crate) fn new(tags: Option<Ends>, chars: Arc<[u8]>) -> Result<JsonStr, Refusal> {
        let tags: Vec<&str> = tags
            .iter()
            .flat_map(|e| std::iter::once(e.close).chain(e.never.iter().copied()))
            .collect();
        if let Some(t) = tags.iter().find(|t| t.is_empty() || t.contains('"')) {
            return Err(Refusal::invalid(format!(
                "internal: the tag {t:?} a JSON string keeps clear of is empty or holds a quote"
            )));
        }
        let mut kids: Vec<Vec<(u8, usize)>> = vec![Vec::new()];
        let mut hit = vec![false];
        for tag in &tags {
            let mut s = 0;
            for &b in tag.as_bytes() {
                s = match kids[s].iter().find(|&&(c, _)| c == b) {
                    Some(&(_, t)) => t,
                    None => {
                        kids.push(Vec::new());
                        hit.push(false);
                        let t = kids.len() - 1;
                        kids[s].push((b, t));
                        t
                    }
                };
            }
            hit[s] = true;
        }
        let n = kids.len();
        if n > usize::from(u16::MAX) {
            return Err(Refusal::invalid(
                "internal: the tags a JSON string keeps clear of are too long".to_owned(),
            ));
        }
        // Breadth first: each state's fallback and its row, the fallback's
        // row complete before it.
        let mut next = vec![0u16; n * 256];
        let mut fail = vec![0usize; n];
        let mut wild = vec![false; n];
        let mut order = VecDeque::from([0usize]);
        while let Some(s) = order.pop_front() {
            let f = fail[s];
            if s != 0 {
                next.copy_within(f * 256..f * 256 + 256, s * 256);
                hit[s] = hit[s] || hit[f];
            }
            wild[s] = kids[s].iter().any(|&(b, _)| !b.is_ascii()) || (s != 0 && wild[f]);
            for &(b, t) in &kids[s] {
                fail[t] = if s == 0 {
                    0
                } else {
                    usize::from(next[f * 256 + usize::from(b)])
                };
                next[s * 256 + usize::from(b)] =
                    u16::try_from(t).expect("the states fit u16, checked above");
                order.push_back(t);
            }
        }
        Ok(JsonStr {
            read: Mutex::new(vec![None; ESCS * n]),
            joins: Mutex::new(HashMap::new()),
            next,
            hit,
            wild,
            chars,
        })
    }

    fn tags(&self) -> usize {
        self.hit.len()
    }

    /// The state `piece`, taken at `state`, leaves the body at; `None` where
    /// it holds no body text there: a raw quote or control character, a broken
    /// escape, a whole tag, or a split character (read as U+FFFD) inside an
    /// escape or where a tag could go on with one.
    pub(crate) fn run(&self, state: usize, piece: &[u8]) -> Option<usize> {
        let n = self.tags();
        let (mut e, mut t) = (
            u8::try_from(state / n).expect("a state's escape place is below ESCS"),
            state % n,
        );
        for c in String::from_utf8_lossy(piece).chars() {
            if c == char::REPLACEMENT_CHARACTER && (e != TEXT || self.wild[t]) {
                return None;
            }
            let mut buf = [0u8; 4];
            for &b in c.encode_utf8(&mut buf).as_bytes() {
                e = esc_next(e, b)?;
                t = usize::from(self.next[t * 256 + usize::from(b)]);
                if self.hit[t] {
                    return None;
                }
            }
        }
        Some(usize::from(e) * n + t)
    }

    /// Whether the string may close at `state`: outside an escape.
    pub(crate) fn closes(&self, state: usize) -> bool {
        state / self.tags() == usize::from(TEXT)
    }

    /// The characters `id` adds to a string, as written (an escape counts its
    /// every character, so a limit holds the decoded string to at most as
    /// many).
    pub(crate) fn len_of(&self, id: u32) -> usize {
        self.chars.get(id as usize).map_or(0, |&n| usize::from(n))
    }

    /// Whether a body at `state` with `room` characters left (`usize::MAX`
    /// for no limit) may take `id`, whose text leaves it at `to`: its
    /// characters and the fewest the escape it stands in still needs fit.
    fn fits_to(&self, id: u32, room: usize, to: usize) -> bool {
        if room == usize::MAX {
            return true;
        }
        let n = self.chars.get(id as usize).copied().unwrap_or(CHARS_CAP);
        n < CHARS_CAP && usize::from(n) + esc_need(self.esc(to)) <= room
    }

    /// Whether a body of `chars` characters at `state` keeps within `room`
    /// characters (`usize::MAX` for no limit), those its open escape still needs
    /// counted.
    pub(crate) fn room_for(&self, state: usize, chars: usize, room: usize) -> bool {
        room == usize::MAX || chars + esc_need(self.esc(state)) <= room
    }

    fn esc(&self, state: usize) -> u8 {
        u8::try_from(state / self.tags()).expect("a state's escape place is below ESCS")
    }

    /// The state `id` (text `piece`) leaves a body at `state` with `room`
    /// characters left, `None` where the body may not take it: no value text
    /// ([`Vocab::is_text`]), no body text there, or past the limit.
    pub(crate) fn take(&self, state: usize, id: u32, room: usize, vocab: &Vocab) -> Option<usize> {
        if !vocab.is_text(id) {
            return None;
        }
        let to = self.run(state, vocab.bytes(id))?;
        self.fits_to(id, room, to).then_some(to)
    }

    /// Whether a body at `state` with `room` characters left may take `id`,
    /// by `read`, this state's tokens: one bit, and the token's run only
    /// where it ends inside an escape under a limit.
    pub(crate) fn fits(
        &self,
        read: &Read,
        state: usize,
        id: u32,
        room: usize,
        vocab: &Vocab,
    ) -> bool {
        if !read.0.has(id) {
            return false;
        }
        if room == usize::MAX {
            return true;
        }
        if !read.1.has(id) {
            return self.fits_to(id, room, usize::from(TEXT));
        }
        self.run(state, vocab.bytes(id))
            .is_some_and(|to| self.fits_to(id, room, to))
    }

    /// The tokens that leave the body text at `state`, and those of them that
    /// leave it inside an escape.
    pub(crate) fn tokens(&self, state: usize, vocab: &Vocab) -> Read {
        if let Some(r) = &relock(&self.read)[state] {
            return r.clone();
        }
        #[cfg(test)]
        super::vocab::SCANS.with(|n| n.set(n.get() + 1));
        let n = vocab.n_vocab();
        let (mut ok, mut open) = (Bits::new(n), Bits::new(n));
        for id in 0..n {
            let id32 = u32::try_from(id).expect("a vocabulary fits u32");
            if !vocab.is_text(id32) {
                continue;
            }
            if let Some(to) = self.run(state, vocab.bytes(id32)) {
                ok.set(id);
                if !self.closes(to) {
                    open.set(id);
                }
            }
        }
        let r: Read = (Arc::new(ok), Arc::new(open));
        relock(&self.read)[state] = Some(r.clone());
        r
    }

    /// The tokens other than `last` whose bytes are `last`'s and then body text
    /// from the start, ascending, each with the body's state after it and the
    /// characters it adds (none for a `last` that is no value text).
    pub(crate) fn joins(&self, last: u32, vocab: &Vocab) -> Arc<[Join]> {
        if let Some(j) = relock(&self.joins).get(&last) {
            return Arc::clone(j);
        }
        let head = vocab.bytes(last);
        let read: Arc<[Join]> = match head.first() {
            Some(&b) if vocab.is_text(last) => vocab
                .starting_with(b)
                .iter()
                .filter(|&&id| id != last && vocab.is_text(id))
                .filter_map(|&id| {
                    let rest = vocab.bytes(id).strip_prefix(head)?;
                    let to = self.run(0, rest).filter(|_| !rest.is_empty())?;
                    Some((id, to, String::from_utf8_lossy(rest).chars().count()))
                })
                .collect(),
            _ => Arc::from([]),
        };
        relock(&self.joins).insert(last, Arc::clone(&read));
        read
    }

    /// Whether a body with `room` characters left (`usize::MAX` for no limit)
    /// may start with `join`.
    pub(crate) fn join_fits(&self, join: &Join, room: usize) -> bool {
        room == usize::MAX || join.2 + esc_need(self.esc(join.1)) <= room
    }

    /// How many states' tokens are read.
    #[cfg(test)]
    pub(crate) fn states_read(&self) -> usize {
        relock(&self.read).iter().flatten().count()
    }

    /// Reads now the tokens of every state a body stands at, so no step reads the
    /// vocabulary for one: an escape begins with a `\`, which no tag holds, so
    /// inside one no part of a tag is open.
    pub(crate) fn read_all(&self, vocab: &Vocab) {
        let n = self.tags();
        for s in (0..ESCS * n).filter(|s| s / n == usize::from(TEXT) || s % n == 0) {
            self.tokens(s, vocab);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The escape places a text leaves a plain body at, `None` where JSON has
    /// no string with it.
    fn esc_after(text: &str) -> Option<u8> {
        text.bytes().try_fold(TEXT, esc_next)
    }

    #[test]
    fn the_escape_table_takes_jsons_escapes_and_only_them() {
        for ok in [
            r#"a\"b"#,
            r#"\\"#,
            r#"\/\b\f\n\r\t"#,
            r#"\u003c"#,
            r#"\uD83D\uDE00"#,
            r#"\ud7ff\ue000"#,
            "<!doctype html>",
            "é",
        ] {
            assert_eq!(esc_after(ok), Some(TEXT), "{ok:?}");
            assert!(
                serde_json::from_str::<String>(&format!("\"{ok}\"")).is_ok(),
                "{ok:?} is a JSON string's body"
            );
        }
        for bad in [
            "a\"b",
            "\n",
            "\t",
            r#"\x"#,
            r#"\u00g0"#,
            r#"\uD83D"#,
            r#"\uDE00"#,
            r#"\uD83Dx"#,
            r#"\uD83D\u0041"#,
        ] {
            let closed = esc_after(bad) == Some(TEXT);
            assert!(!closed, "{bad:?} closes");
            assert!(
                serde_json::from_str::<String>(&format!("\"{bad}\"")).is_err(),
                "{bad:?} is no JSON string's body"
            );
        }
        // Open escapes: each needs at least its count before the close.
        for (open, need) in [(r"\", 1), (r"\u", 4), (r"\uD8", 8), (r"\uD83D\", 5)] {
            let e = esc_after(open).expect("an open escape");
            assert_eq!(esc_need(e), need, "{open:?}");
        }
    }
}
