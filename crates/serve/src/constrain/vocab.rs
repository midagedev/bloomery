//! What the vocabulary says about each token, read once when the server binds.
//!
//! A free string may take any token whose text its quoting lets through, so
//! which tokens those are is a property of the vocabulary alone: one decode of
//! every id at bind, not a scan a request or a step repeats. A JSON string's
//! body ([`JsonStr`]: JSON's escapes, and inside markup none of the format's
//! tags) and a raw value's automaton ([`RawTags`]) are built for each set of
//! tags on first use (a handful ever occur), and those of a call in the server's
//! own format at its start ([`Vocab::read_for`]); the plain JSON body's every
//! state and the index of ids by their bytes ([`Vocab::writing`]) are read
//! here, at bind.
//! A token's text is its single-id decode. A byte-level token that is half a
//! character has none: its decode is the replacement character, the same for
//! every half. What such a token writes is its bytes ([`Vocab::bytes`]), which a
//! walk compares, and a value's automata read each half as that character, which
//! holds none of the bytes a JSON body or a tag reads: they refuse it only where
//! a split character could matter (inside an escape, or where a tag could go on
//! with one).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde_json::json;

use super::jsonstr::JsonStr;
use super::raw::{Ends, RawTags};
use super::{Ask, Refusal, schema};
use crate::api::relock;
use crate::engine::Tokenizer;

#[cfg(test)]
thread_local! {
    /// The times this thread has read the whole vocabulary for a state of a body or of
    /// a raw value's automaton.
    pub(super) static SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A set of ids.
#[derive(Debug)]
pub(crate) struct Bits(Vec<u64>);

impl Bits {
    pub(crate) fn new(n: usize) -> Bits {
        Bits(vec![0; n.div_ceil(64)])
    }

    pub(crate) fn set(&mut self, id: usize) {
        self.0[id / 64] |= 1 << (id % 64);
    }

    /// Whether `id` is in the set; an id past the vocabulary is not.
    pub(crate) fn has(&self, id: u32) -> bool {
        let id = id as usize;
        self.0.get(id / 64).is_some_and(|w| w >> (id % 64) & 1 == 1)
    }
}

/// Characters a count holds exactly; a longer token counts as this many and
/// fits no length limit.
pub(super) const CHARS_CAP: u8 = u8::MAX;

/// Whether `piece` begins with JSON's whitespace and then ends, or goes on with
/// what JSON writes outside its strings or with a tag.
fn goes_on(piece: &str) -> bool {
    let rest = piece.trim_start_matches([' ', '\t', '\r', '\n']);
    rest.len() < piece.len()
        && match rest.as_bytes().first() {
            None | Some(b'"' | b'{' | b'}' | b'[' | b']' | b',' | b':' | b'-' | b'<') => true,
            Some(b) if b.is_ascii_digit() => true,
            Some(_) => ["true", "false", "null"]
                .iter()
                .any(|word| word.starts_with(rest) || rest.starts_with(word)),
        }
}

/// The vocabulary read once: every id's text, its length in characters, the
/// stop ids, the special ids, and the JSON string bodies.
pub(crate) struct Vocab {
    /// Every id's text, concatenated; id `i` is `text[at[i]..at[i + 1]]`.
    text: String,
    at: Vec<u32>,
    /// Every id's bytes, held as `text` holds its text ([`Vocab::bytes`]).
    bytes: Vec<u8>,
    bytes_at: Vec<u32>,
    longest: usize,
    chars: Arc<[u8]>,
    /// The ids that write any byte, by the first of them.
    first: Vec<Vec<u32>>,
    /// The ids whose text is only a JSON number's characters (digits, sign,
    /// point, exponent), ascending.
    numeric: Vec<u32>,
    /// The ids whose text is whitespace, or whitespace and then what JSON or a
    /// tag goes on with ([`goes_on`]), ascending.
    spaced: Vec<u32>,
    /// The ids whose text holds a `<`.
    angled: Bits,
    /// The ids that write any byte, by the bytes, each list ascending.
    by_bytes: HashMap<Box<[u8]>, Vec<u32>>,
    stops: Arc<[u32]>,
    special: Bits,
    /// The JSON string bodies built so far, by the tags they keep clear of
    /// (`None`: the plain body, built and read at bind).
    json: Mutex<HashMap<Option<Ends>, Arc<JsonStr>>>,
    /// The raw values' automata built so far, by their tags.
    raw: Mutex<HashMap<Ends, Arc<RawTags>>>,
}

impl Vocab {
    /// Reads `tok`: one single-id decode for each of its ids.
    pub(crate) fn read(tok: &dyn Tokenizer) -> Vocab {
        let n = tok.n_vocab();
        let stops: Arc<[u32]> = tok.stops().into();
        let mut text = String::new();
        let mut at = Vec::with_capacity(n + 1);
        let mut bytes = Vec::new();
        let mut bytes_at = Vec::with_capacity(n + 1);
        let mut chars = Vec::with_capacity(n);
        let mut first: Vec<Vec<u32>> = vec![Vec::new(); 256];
        let mut numeric = Vec::new();
        let mut by_bytes: HashMap<Box<[u8]>, Vec<u32>> = HashMap::new();
        let mut special = Bits::new(n);
        let mut spaced = Vec::new();
        let mut angled = Bits::new(n);
        for id in 0..n {
            let id32 = u32::try_from(id).expect("a vocabulary fits u32");
            at.push(u32::try_from(text.len()).expect("the vocabulary's text fits u32"));
            bytes_at.push(u32::try_from(bytes.len()).expect("the vocabulary's bytes fit u32"));
            let piece = tok.decode(&[id32]);
            let raw = tok.piece_bytes(id32);
            // Whole characters are the text the reader of a reply sees.
            let raw = match std::str::from_utf8(&raw) {
                Ok(_) => piece.as_bytes(),
                Err(_) => &raw,
            };
            let n_chars = piece.chars().count();
            chars.push(u8::try_from(n_chars).unwrap_or(CHARS_CAP));
            if let Some(&b) = raw.first() {
                first[usize::from(b)].push(id32);
                match by_bytes.get_mut(raw) {
                    Some(ids) => ids.push(id32),
                    None => {
                        by_bytes.insert(raw.into(), vec![id32]);
                    }
                }
            }
            bytes.extend_from_slice(raw);
            let stop = stops.contains(&id32);
            if tok.is_special(id32) {
                special.set(id);
            }
            if piece.contains('<') {
                angled.set(id);
            }
            if !stop && goes_on(&piece) {
                spaced.push(id32);
            }
            if !stop
                && !piece.is_empty()
                && piece
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b"+-.eE".contains(&b))
            {
                numeric.push(id32);
            }
            text.push_str(&piece);
        }
        at.push(u32::try_from(text.len()).expect("the vocabulary's text fits u32"));
        bytes_at.push(u32::try_from(bytes.len()).expect("the vocabulary's bytes fit u32"));
        let longest = at
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .expect("a model's vocabulary is non-empty");
        let chars: Arc<[u8]> = chars.into();
        let plain = Arc::new(
            JsonStr::new(None, Arc::clone(&chars))
                .expect("a body that keeps clear of no tag builds"),
        );
        let vocab = Vocab {
            json: Mutex::new(HashMap::from([(None, Arc::clone(&plain))])),
            text,
            at,
            bytes,
            bytes_at,
            longest,
            chars,
            first,
            numeric,
            spaced,
            angled,
            by_bytes,
            stops,
            special,
            raw: Mutex::new(HashMap::new()),
        };
        plain.read_all(&vocab);
        vocab
    }

    /// Builds and reads now the bodies and automata a call of `ask`'s format may stand
    /// in, for a server's start: those of one tool that takes an argument of any value, an
    /// array of any and any others. A format or a vocabulary that holds no such call has
    /// none to read, and a request that asks for one is told so by name.
    pub(crate) fn read_for(ask: &Ask<'_>) {
        let any = json!([{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"a": {}, "b": {"type": "array"}}}}}]);
        if schema::watch(&any, ask).is_err() {
            return;
        }
        let json: Vec<_> = relock(&ask.vocab.json).values().cloned().collect();
        let raw: Vec<_> = relock(&ask.vocab.raw).values().cloned().collect();
        for body in json {
            body.read_all(ask.vocab);
        }
        for tags in raw {
            tags.read_all(ask.vocab);
        }
    }

    /// The byte length of the longest piece.
    pub(crate) fn longest_piece(&self) -> usize {
        self.longest
    }

    pub(crate) fn n_vocab(&self) -> usize {
        self.chars.len()
    }

    pub(crate) fn stops(&self) -> &Arc<[u32]> {
        &self.stops
    }

    /// A JSON string's body that spells none of `tags`' (none for `None`),
    /// built on first use.
    pub(crate) fn json_str(&self, tags: Option<Ends>) -> Result<Arc<JsonStr>, Refusal> {
        if let Some(t) = relock(&self.json).get(&tags) {
            return Ok(Arc::clone(t));
        }
        let built = Arc::new(JsonStr::new(tags, Arc::clone(&self.chars))?);
        let mut cache = relock(&self.json);
        Ok(Arc::clone(cache.entry(tags).or_insert(built)))
    }

    /// The automaton of a raw value whose format reads it by `ends`, built
    /// on first use with `tok`, this vocabulary's tokenizer.
    pub(crate) fn raw_tags(
        &self,
        ends: Ends,
        tok: &dyn Tokenizer,
    ) -> Result<Arc<RawTags>, Refusal> {
        if let Some(t) = relock(&self.raw).get(&ends) {
            return Ok(Arc::clone(t));
        }
        let built = Arc::new(RawTags::new(ends, tok, self)?);
        let mut cache = relock(&self.raw);
        Ok(Arc::clone(cache.entry(ends).or_insert(built)))
    }

    /// The bodies and automata built so far, and the states read of them.
    #[cfg(test)]
    pub(crate) fn built(&self) -> (usize, usize) {
        let (json, raw) = (relock(&self.json), relock(&self.raw));
        let bodies = json.values().map(|body| body.states_read());
        let states = bodies.chain(raw.values().map(|tags| tags.states_read()));
        (json.len() + raw.len(), states.sum())
    }

    /// Whether `id` may be text a value holds: a non-empty piece, neither a
    /// stop nor a special token.
    pub(crate) fn is_text(&self, id: u32) -> bool {
        !self.piece(id).is_empty() && !self.stops.contains(&id) && !self.special.has(id)
    }

    /// The text of `id`, empty for an id past the vocabulary.
    pub(crate) fn piece(&self, id: u32) -> &str {
        let id = id as usize;
        match (self.at.get(id), self.at.get(id + 1)) {
            (Some(&a), Some(&b)) => &self.text[a as usize..b as usize],
            _ => "",
        }
    }

    /// The bytes `id` writes: its text's, or, of a token that is or ends in half
    /// a character, its own. Empty for an id past the vocabulary.
    pub(crate) fn bytes(&self, id: u32) -> &[u8] {
        let id = id as usize;
        match (self.bytes_at.get(id), self.bytes_at.get(id + 1)) {
            (Some(&a), Some(&b)) => &self.bytes[a as usize..b as usize],
            _ => &[],
        }
    }

    /// The ids whose bytes begin with `b`, ascending.
    pub(crate) fn starting_with(&self, b: u8) -> &[u32] {
        &self.first[usize::from(b)]
    }

    /// The ids whose bytes are exactly `bytes`, ascending: one lookup, where a
    /// scan of [`Vocab::starting_with`] reads every id of a first byte.
    pub(crate) fn writing(&self, bytes: &[u8]) -> &[u32] {
        self.by_bytes.get(bytes).map_or(&[], Vec::as_slice)
    }

    /// The ids whose text is only a JSON number's characters, ascending.
    pub(crate) fn numeric(&self) -> &[u32] {
        &self.numeric
    }

    /// The ids whose text begins with whitespace and that a JSON text holds
    /// outside its strings, ascending ([`goes_on`]).
    pub(crate) fn spaced(&self) -> &[u32] {
        &self.spaced
    }

    /// Whether `id`'s text holds a `<`.
    pub(crate) fn angled(&self, id: u32) -> bool {
        self.angled.has(id)
    }

    /// Whether some id's text is a non-empty prefix of `tail`. A stop id is none of them.
    pub(crate) fn prefixes_of(&self, tail: &str) -> bool {
        let Some(&b) = tail.as_bytes().first() else {
            return false;
        };
        self.first[usize::from(b)]
            .iter()
            .any(|&id| !self.stops.contains(&id) && tail.starts_with(self.piece(id)))
    }
}
