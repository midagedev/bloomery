//! Amazon Ergo's tool calls: the JSON markup its chat template teaches (the assistant
//! `tool_calls` branch), parsed out of the text after the reasoning span.
//!
//! ```text
//! <ctrl1>REASONING<ctrl2>CONTENT<ctrl3>{"name":"get_weather","arguments":{"location":"Seoul"}}<ctrl4><ctrl3>{"name":"get_time","arguments":{}}<ctrl4>
//! ```
//!
//! An assistant turn is the reasoning between `<ctrl1>` and `<ctrl2>` (every turn has the
//! span, empty when there is no reasoning), the content, then each call as one compact JSON
//! object between `<ctrl3>` and `<ctrl4>`: its `name`, then its `arguments`. The template
//! writes the calls back to back, nothing between them, and no call id; the turn ends at
//! `<ctrl100>`. A tool result is a turn of its own, labelled `CodeExecutor`, and the n-th
//! result answers the n-th call. The template writes `arguments` as the request gave it: an
//! object through `tojson`, or a string's text verbatim; both spellings parse, the string's
//! body read as the object it holds.
//!
//! The body is the Hermes body ([`crate::hermes`]: one JSON object holding a `name` string and
//! an `arguments` object and nothing else), in tags of Ergo's own, so a call's body is read by
//! the one reader. A call is emitted when its `<ctrl4>` arrives, its `arguments` the JSON
//! object serialized compactly in the model's key order. Text before, between and after calls
//! is content, whitespace included: the template writes no layout between its parts. A call
//! that does not follow the markup — a body that is not one JSON object holding a `name`
//! string and an `arguments` object, or a `<ctrl3>` still open when the generation ends — is
//! an [`ErgoCallError`], never content and never dropped; the chat parser reads a generation
//! the token limit cut inside a call as an answer, not as this error
//! ([`crate::dsml::ChatParser::try_finish_at`]). The call a scan has opened and not closed is
//! reported as it is read ([`Scanned::open`]): its name and `arguments` object once their start
//! is read, and the compact JSON of the object so far, a prefix of the arguments the call closes
//! with. Every decision is independent of how the text and special-token offsets were cut into
//! pieces. A tag the vocabulary holds as one special token (`<ctrl3>` and `<ctrl4>` are control
//! tokens) is markup only where that token wrote it ([`SpecialTags`]); ordinary tokens spelling
//! it stay text.

use crate::callstream::Progress;
use crate::constrain::{Call, CallMode, Fun, Part, Refusal, call};
use crate::dsml::{Scanned, ToolCall};
use crate::engine::Tokenizer;
use crate::hermes::{self, HermesError};
use crate::reasoning::{Marked, SpecialTags, partial_suffix};

/// Opens a call.
pub const CALL_OPEN: &str = "<ctrl3>";
/// Closes a call.
pub const CALL_CLOSE: &str = "<ctrl4>";

/// A generation whose tool-call markup does not parse. `index` counts calls in the generation
/// from 0.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ErgoCallError {
    /// The stream ended inside a call.
    #[error("tool call {index} is not closed by {CALL_CLOSE} when the generation ends: {text:?}")]
    Unterminated { index: usize, text: String },
    /// The body between the tags is not one JSON object.
    #[error("tool call {index} holds no JSON object: {found:?}")]
    NotJson { index: usize, found: String },
    /// No non-empty `name` string.
    #[error("tool call {index} names no function: {found:?}")]
    NoName { index: usize, found: String },
    /// `arguments` is neither a JSON object nor a string holding one.
    #[error("tool call {index} ({name}) carries no arguments object: {found:?}")]
    NoArguments {
        index: usize,
        name: String,
        found: String,
    },
    /// A key besides `name` and `arguments`.
    #[error("tool call {index} ({name}) carries the unknown key {key:?}")]
    UnknownKey {
        index: usize,
        name: String,
        key: String,
    },
}

impl ErgoCallError {
    /// The text of the call the generation ended inside, when that is the whole fault: markup
    /// that read as the template's so far and was not closed.
    pub(crate) fn unclosed(&self) -> Option<String> {
        match self {
            ErgoCallError::Unterminated { text, .. } => Some(text.clone()),
            _ => None,
        }
    }
}

impl From<HermesError> for ErgoCallError {
    /// The body reader's refusal, as this markup's own (the faults of a body are the same
    /// whatever tags hold it).
    fn from(e: HermesError) -> Self {
        match e {
            HermesError::Unterminated { index, text } => {
                ErgoCallError::Unterminated { index, text }
            }
            HermesError::NotJson { index, found } => ErgoCallError::NotJson { index, found },
            HermesError::NoName { index, found } => ErgoCallError::NoName { index, found },
            HermesError::NoArguments { index, name, found } => {
                ErgoCallError::NoArguments { index, name, found }
            }
            HermesError::UnknownKey { index, name, key } => {
                ErgoCallError::UnknownKey { index, name, key }
            }
        }
    }
}

/// Streaming scanner over the text after the reasoning span.
#[derive(Clone, Debug, Default)]
pub struct ErgoScan {
    /// Inside a call (its `<ctrl3>` consumed).
    inside: bool,
    /// Text not yet decided.
    buf: Marked,
    specials: SpecialTags,
    calls: usize,
}

impl ErgoScan {
    /// Reads call tags only where their special tokens wrote them, for those `tok` holds as one
    /// special token.
    pub(crate) fn read_specials(&mut self, tok: &dyn Tokenizer) {
        self.specials = SpecialTags::of(tok, &[CALL_OPEN, CALL_CLOSE]);
    }

    /// Feeds text whose special tokens' texts are at `specials` (byte offset and length,
    /// ascending); returns the content that may be sent and the calls that closed.
    pub fn push(
        &mut self,
        piece: &str,
        specials: &[(usize, usize)],
    ) -> Result<Scanned, ErgoCallError> {
        self.buf.push(piece, specials);
        let mut out = Scanned::default();
        loop {
            if self.inside {
                let Some(end) = self.specials.find(&self.buf, CALL_CLOSE) else {
                    out.open =
                        hermes::partial_call(&self.buf.text, CALL_CLOSE).map(|(name, args)| {
                            Progress {
                                index: self.calls,
                                name,
                                args,
                            }
                        });
                    return Ok(out);
                };
                let (name, arguments) = hermes::parse_call(&self.buf.text[..end], self.calls)?;
                out.calls.push(ToolCall {
                    index: self.calls,
                    name,
                    arguments,
                });
                self.calls += 1;
                self.buf.take_front(end + CALL_CLOSE.len());
                self.inside = false;
            } else if let Some(at) = self.specials.find(&self.buf, CALL_OPEN) {
                self.buf.take_text_into(at, &mut out.content);
                self.buf.take_front(CALL_OPEN.len());
                self.inside = true;
            } else {
                let upto = self.buf.text.len() - partial_suffix(&self.buf.text, CALL_OPEN);
                self.buf.take_text_into(upto, &mut out.content);
                return Ok(out);
            }
        }
    }

    /// Releases what is held at the end of the stream; a call still open is an error, and an
    /// incomplete opening tag is text.
    pub fn finish(&mut self) -> Result<Scanned, ErgoCallError> {
        let rest = std::mem::take(&mut self.buf).text;
        if self.inside {
            return Err(ErgoCallError::Unterminated {
                index: self.calls,
                text: format!("{CALL_OPEN}{rest}"),
            });
        }
        Ok(Scanned {
            content: rest,
            ..Scanned::default()
        })
    }
}

/// The call this markup spells, as the parts structured output forces: the inverse of
/// [`ErgoScan`]. `{"name":NAME,"arguments":{…}}` between the tags, spelled as the template
/// spells it (compact), the name a choice among `funs` when there are several, the arguments
/// one JSON object of the function's parameters. The opener is `<ctrl3>`.
pub(crate) fn call_parts(funs: &[Fun<'_>], mode: CallMode) -> Result<Call, Refusal> {
    let body = call(funs, "{\"name\":\"", str::to_owned, |f| {
        let mut parts = vec![Part::Text("\",\"arguments\":".to_owned())];
        parts.extend(f.object()?);
        parts.push(Part::Text(format!("}}{CALL_CLOSE}")));
        Ok(parts)
    })?;
    Ok(Call::opened(CALL_OPEN, mode, body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Decoder;
    use crate::mock::MockTokenizer;

    const OPEN_ID: u32 = 900;
    const CLOSE_ID: u32 = 901;

    /// The mock's vocabulary with `<ctrl3>` and `<ctrl4>` one special token each, as Ergo's vocabulary
    /// holds them (control tokens).
    struct CtrlTokenizer;

    impl Tokenizer for CtrlTokenizer {
        fn encode(&self, text: &str) -> Vec<u32> {
            match text {
                CALL_OPEN => vec![OPEN_ID],
                CALL_CLOSE => vec![CLOSE_ID],
                t => MockTokenizer.encode(t),
            }
        }
        fn guard<'a>(&self, text: &'a str, mark: &str) -> std::borrow::Cow<'a, str> {
            MockTokenizer.guard(text, mark)
        }
        fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
            MockTokenizer.encode_marked(text, mark)
        }
        fn decode(&self, ids: &[u32]) -> String {
            MockTokenizer.decode(ids)
        }
        fn decoder(&self) -> Box<dyn Decoder> {
            MockTokenizer.decoder()
        }
        fn bos(&self) -> Option<u32> {
            MockTokenizer.bos()
        }
        fn eos(&self) -> u32 {
            MockTokenizer.eos()
        }
        fn add_bos(&self) -> bool {
            false
        }
        fn n_vocab(&self) -> usize {
            MockTokenizer.n_vocab() + 2
        }
        fn is_special(&self, id: u32) -> bool {
            id == OPEN_ID || id == CLOSE_ID || MockTokenizer.is_special(id)
        }
    }

    /// `text` pushed in the pieces cut at `cuts`, the special tokens' texts at `specials` (offsets of
    /// the whole text; a cut never falls inside one, as a token arrives whole), then finished: the
    /// content and the calls (name, arguments) read.
    fn read(
        text: &str,
        specials: &[(usize, usize)],
        cuts: &[usize],
    ) -> Result<(String, Vec<(String, String)>), ErgoCallError> {
        let mut scan = ErgoScan::default();
        scan.read_specials(&CtrlTokenizer);
        let (mut content, mut calls) = (String::new(), Vec::new());
        let mut at = 0;
        for end in cuts.iter().copied().chain([text.len()]) {
            let here: Vec<(usize, usize)> = specials
                .iter()
                .filter(|&&(s, _)| s >= at && s < end)
                .map(|&(s, len)| (s - at, len))
                .collect();
            let out = scan.push(&text[at..end], &here)?;
            content.push_str(&out.content);
            calls.extend(out.calls.into_iter().map(|c| (c.name, c.arguments)));
            at = end;
        }
        content.push_str(&scan.finish()?.content);
        Ok((content, calls))
    }

    /// A tag the vocabulary holds as one special token is markup only where that token wrote it: the
    /// same characters in ordinary tokens are content, and a close in ordinary tokens inside a call's
    /// string does not end the call. Read under every cut that falls between tokens. FAIL-first: with
    /// the tags read by their text (`SpecialTags` left empty), the ordinary spellings read as markup.
    #[test]
    fn a_tag_held_as_one_token_is_markup_only_where_that_token_wrote_it() {
        let body = r#"{"name":"get_time","arguments":{}}"#;
        let text = format!("a{CALL_OPEN}{body}{CALL_CLOSE}b");
        let close_at = 1 + CALL_OPEN.len() + body.len();
        let tokens = [(1, CALL_OPEN.len()), (close_at, CALL_CLOSE.len())];
        let boundaries: Vec<usize> = (0..=text.len())
            .filter(|&c| {
                text.is_char_boundary(c) && tokens.iter().all(|&(s, len)| !(c > s && c < s + len))
            })
            .collect();
        for &cut in &boundaries {
            let got = read(&text, &tokens, &[cut]).expect("parses");
            assert_eq!(
                got,
                (
                    "ab".to_owned(),
                    vec![("get_time".to_owned(), "{}".to_owned())]
                ),
                "cut at {cut}"
            );
        }
        // The same characters, written by ordinary tokens: text, whole.
        for &cut in &boundaries {
            let got = read(&text, &[], &[cut]).expect("no call to refuse");
            assert_eq!(got, (text.clone(), vec![]), "cut at {cut}");
        }
        // A close spelled in ordinary tokens inside a string is the string's, the special one ends it.
        let inner = format!(r#"{{"name":"f","arguments":{{"s":"{CALL_CLOSE}"}}}}"#);
        let text = format!("{CALL_OPEN}{inner}{CALL_CLOSE}");
        let close_at = CALL_OPEN.len() + inner.len();
        let (content, calls) = read(
            &text,
            &[(0, CALL_OPEN.len()), (close_at, CALL_CLOSE.len())],
            &[],
        )
        .expect("parses");
        assert_eq!(content, "");
        assert_eq!(
            calls,
            vec![("f".to_owned(), format!(r#"{{"s":"{CALL_CLOSE}"}}"#))]
        );
    }
}
