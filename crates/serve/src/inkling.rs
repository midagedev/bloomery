//! Inkling 2's block protocol: the parser that turns one generation into `reasoning_content`,
//! `content` and `tool_calls` (`common/parsers/inkling.cpp` in the reference).
//!
//! The assistant turn is a list of blocks, each opened by `<|message_model|>` and closed by
//! `<|end_message|>`; the template ends the prompt at the last message, so the model writes its
//! own first header:
//!
//! ```text
//! <|message_model|><|content_thinking|>chain of thought<|end_message|>
//! <|message_model|><|content_text|>the answer<|end_message|>
//! <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Seoul"}}<|end_message|>
//! ```
//!
//! A thinking block is the reasoning, a text block the content (blocks of one kind concatenate),
//! and a block headed by a function's name a call whose body is `{"name":NAME,"args":OBJECT}`:
//! the name there is the header's, and the arguments are one JSON object, kept compact in the
//! model's key order. With the reasoning not split out ([`InklingScan::new`] with `false`) a
//! thinking block stays in `content`, its tags with it, as the reference's parser leaves it.
//!
//! A block tag the vocabulary holds as one special token is markup only where that token wrote it
//! (`SpecialTags`). Every decision depends on the text and its special tokens only, never on how
//! it was cut into pieces: an open thinking or text block releases its text as it arrives (holding back the tail that could still
//! become `<|end_message|>`), a call is reported as it is read ([`Scanned::open`]: its name once
//! `<|content_invoke_tool_json|>` is whole, and the arguments so far once their first byte is read)
//! and closes when its `<|end_message|>` is whole. A block whose header is followed by no plain
//! name and `<|content_invoke_tool_json|>` (prose where the name goes, an empty name, a name with
//! `<` or a line break) is no call: it is content as the model wrote it, header and end tag with
//! it, as a request that reads no call gets every block of another kind, and the blocks around it
//! (the reasoning, the calls before and after) are read as ever. A call whose name was read and
//! whose body is not the template's, arguments that are no JSON object, and a call still open when
//! the generation ends are an [`InklingError`], never content and never dropped; the chat parser
//! reads a generation the token limit cut inside a call as an answer, not as this error
//! ([`crate::dsml::ChatParser::try_finish_at`]). Text outside any block is content.

use serde_json::Value;

use crate::callstream::{Progress, held};
use crate::constrain::{Call, CallMode, Fun, Part, Refusal, Style, call};
use crate::dsml::{Scanned, ToolCall};
use crate::engine::Tokenizer;
use crate::hermes::{compact_prefix, quote};
use crate::mistral::{ValueEnd, value_end};
use crate::reasoning::{Marked, SpecialTags, partial_suffix};

/// Opens every block of the assistant's turn.
pub const HEADER: &str = "<|message_model|>";
/// Opens a thinking block.
pub const THINK: &str = "<|content_thinking|>";
/// Opens a text block.
pub const TEXT: &str = "<|content_text|>";
/// Between a call's name (the header's) and its body.
pub const TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// Closes every block.
pub const END: &str = "<|end_message|>";
/// The protocol's block tags: a reply's scan and a prompt's guard
/// ([`crate::dsml::ToolFormat::tags`]) take them from here.
pub(crate) const TAGS: &[&str] = &[HEADER, THINK, TEXT, TOOL_JSON, END];
/// A header and a text block's opener: the template's own start of an assistant turn that is only
/// text. A prompt that ends with it leaves the model inside its answer block, so it writes no
/// thinking ([`InklingScan::in_answer`]); this is the generation prompt of a request for no
/// thinking.
pub const ANSWER: &str = "<|message_model|><|content_text|>";

/// What ends a generation whose prompt ended with [`ANSWER`]: the model opening a thinking block
/// or another text block after the answer block closed. A request for no thinking has its answer
/// in that block, so a block of either kind after it is the model going on past its answer
/// (thinking it was asked not to do, or the answer again); the text block's text would join the
/// answer's in `content` and the thinking block's leak as `reasoning_content`. A call block after
/// the answer is the turn's own and runs on.
#[must_use]
pub fn after_answer_stops() -> [String; 2] {
    [format!("{HEADER}{THINK}"), format!("{HEADER}{TEXT}")]
}

/// Whether `word` is one of [`after_answer_stops`]: a stop the server set, not one the client
/// sent.
#[must_use]
pub fn is_after_answer_stop(word: &str) -> bool {
    after_answer_stops().iter().any(|s| s == word)
}

/// A generation whose block markup does not parse. `index` counts calls in the generation from 0.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InklingError {
    /// The stream ended inside a block header or a call.
    #[error("tool call {index} is not closed when the generation ends: {text:?}")]
    Unterminated { index: usize, text: String },
    /// A call whose body is not `{"name":NAME,"args":OBJECT}` and its end.
    #[error("tool call {index} ({name}) is not the template's call body: {found:?}")]
    BadCall {
        index: usize,
        name: String,
        found: String,
    },
}

impl InklingError {
    /// The text of the call the generation ended inside, when that is the whole fault.
    pub(crate) fn unclosed(&self) -> Option<String> {
        match self {
            InklingError::Unterminated { text, .. } => Some(text.clone()),
            InklingError::BadCall { .. } => None,
        }
    }
}

/// Where the scan is in the turn.
#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    /// Between blocks, or before the first.
    Idle,
    /// A header is read; what kind of block it opens is not.
    Kind,
    /// Inside a thinking block.
    Thinking,
    /// Inside a text block.
    Text,
    /// Inside a JSON document written in the answer block ([`InklingScan::verbatim`]): every byte
    /// is the document's.
    Verbatim,
    /// Inside a block that is no call, because calls are off or its header is followed by no
    /// function name: content, its end tag with it.
    Plain,
    /// A call's name, from after the header.
    Name,
    /// The body's fixed opening, `{"name":NAME,"args":`.
    Prefix { name: String },
    /// The arguments' object.
    Args { name: String },
    /// The object read (`raw` as the model wrote it, `args` compact), the body's `}` and
    /// `<|end_message|>` to come.
    Close {
        name: String,
        args: String,
        raw: String,
    },
}

/// Streaming scanner over one generation.
#[derive(Clone, Debug)]
pub struct InklingScan {
    /// Whether the thinking blocks are the reasoning (else content, tags included).
    extract: bool,
    /// Whether a block headed by a function's name is a call (else content as written).
    calls_on: bool,
    state: State,
    /// Text not yet decided.
    buf: Marked,
    specials: SpecialTags,
    calls: usize,
    /// The blocks read as content because no function name followed their header.
    unnamed: usize,
}

impl InklingScan {
    /// A scan; `extract` splits the thinking blocks out as the reasoning.
    #[must_use]
    pub fn new(extract: bool) -> Self {
        InklingScan {
            extract,
            calls_on: true,
            state: State::Idle,
            buf: Marked::default(),
            specials: SpecialTags::default(),
            calls: 0,
            unnamed: 0,
        }
    }

    /// The scan of a generation whose prompt ended with [`ANSWER`]: the model is already inside a
    /// text block, so its first text is the block's and the block's end closes it.
    #[must_use]
    pub fn in_answer(mut self) -> Self {
        self.state = State::Text;
        self
    }

    /// The scan of a generation that is one JSON document written in the answer block ([`ANSWER`]
    /// ends the prompt): its program is the whole reply and ends it, so every byte is the
    /// document's, and a string of it that spells a block's end or header is text, never the end of
    /// the block or the start of the next.
    #[must_use]
    pub fn verbatim(mut self) -> Self {
        self.state = State::Verbatim;
        self
    }

    /// The scan of a request that asks for no tool call (no tools, or `tool_choice: "none"`): the
    /// thinking and text blocks are read as ever, and a block headed by anything else is content
    /// as the model wrote it, markup included, never a call.
    #[must_use]
    pub fn without_calls(mut self) -> Self {
        self.calls_on = false;
        self
    }

    /// How many blocks of the turn so far were read as content because no function name followed
    /// their header (prose, an empty name, a name with `<` or a line break). A block of a request
    /// that reads no call ([`InklingScan::without_calls`]) is no such block.
    #[must_use]
    pub fn unnamed_blocks(&self) -> usize {
        self.unnamed
    }

    /// Reads the block tags only where their special tokens wrote them, for those `tok` holds as
    /// one special token.
    pub(crate) fn read_specials(&mut self, tok: &dyn Tokenizer) {
        self.specials = SpecialTags::of(tok, TAGS);
    }

    /// [`InklingScan::push_marked`] of text no special token wrote.
    pub fn push(&mut self, piece: &str) -> Result<Scanned, InklingError> {
        self.push_marked(piece, &[])
    }

    /// Feeds text whose special tokens' texts are at `specials` (byte offset and length,
    /// ascending); returns what may be sent and the calls that closed.
    pub fn push_marked(
        &mut self,
        piece: &str,
        specials: &[(usize, usize)],
    ) -> Result<Scanned, InklingError> {
        self.buf.push(piece, specials);
        let mut out = Scanned::default();
        while self.step(&mut out)? {}
        out.open = self.open_call();
        Ok(out)
    }

    /// Releases what is held at the end of the stream: a block's text goes to its channel, text
    /// between blocks is content, and a header or a call the stream ends inside is the error.
    pub fn finish(&mut self) -> Result<Scanned, InklingError> {
        let mut out = Scanned::default();
        let buf = std::mem::take(&mut self.buf).text;
        let unterminated = |text: String| InklingError::Unterminated {
            index: self.calls,
            text,
        };
        match std::mem::replace(&mut self.state, State::Idle) {
            State::Idle => out.content = buf,
            State::Thinking => self.thinking_text(&buf, &mut out),
            State::Text | State::Verbatim => out.content = buf,
            State::Plain => out.content = buf,
            State::Kind if !self.calls_on => out.content = format!("{HEADER}{buf}"),
            State::Kind => return Err(unterminated(format!("{HEADER}{buf}"))),
            State::Name => return Err(unterminated(format!("{HEADER}{buf}"))),
            State::Prefix { name } => {
                return Err(unterminated(format!("{HEADER}{name}{TOOL_JSON}{buf}")));
            }
            State::Args { name } => {
                return Err(unterminated(format!(
                    "{HEADER}{name}{TOOL_JSON}{}{buf}",
                    prefix(&name)
                )));
            }
            State::Close { name, raw, .. } => {
                return Err(unterminated(format!(
                    "{HEADER}{name}{TOOL_JSON}{}{raw}{buf}",
                    prefix(&name)
                )));
            }
        }
        Ok(out)
    }

    /// [`InklingScan::finish`] of a generation that was cut: a header with nothing after it that
    /// says what it opens is the start of a block that never came, so it is no text.
    pub(crate) fn finish_cut(&mut self) -> Result<Scanned, InklingError> {
        if self.state == State::Kind {
            self.state = State::Idle;
            self.buf = Marked::default();
        }
        self.finish()
    }

    /// One step of the state machine; whether it consumed anything and may go on.
    fn step(&mut self, out: &mut Scanned) -> Result<bool, InklingError> {
        match self.state.clone() {
            State::Idle => {
                let Some(at) = self.specials.find(&self.buf, HEADER) else {
                    let upto = self.buf.text.len() - partial_suffix(&self.buf.text, HEADER);
                    self.buf.take_text_into(upto, &mut out.content);
                    return Ok(false);
                };
                self.buf.take_text_into(at, &mut out.content);
                self.buf.take_front(HEADER.len());
                self.state = State::Kind;
                Ok(true)
            }
            State::Kind => {
                if self.specials.at(&self.buf, 0, THINK) {
                    self.buf.take_front(THINK.len());
                    if !self.extract {
                        out.content.push_str(THINK);
                    }
                    self.state = State::Thinking;
                } else if self.specials.at(&self.buf, 0, TEXT) {
                    self.buf.take_front(TEXT.len());
                    self.state = State::Text;
                } else if held(THINK, &self.buf.text) || held(TEXT, &self.buf.text) {
                    return Ok(false);
                } else if self.calls_on {
                    self.state = State::Name;
                } else {
                    self.plain_block(out);
                }
                Ok(true)
            }
            State::Thinking => {
                let (text, ended) = self.block_text();
                self.thinking_text(&text, out);
                if ended && !self.extract {
                    out.content.push_str(END);
                }
                Ok(ended)
            }
            State::Text => {
                let (text, ended) = self.block_text();
                out.content.push_str(&text);
                Ok(ended)
            }
            State::Verbatim => {
                out.content.push_str(&std::mem::take(&mut self.buf).text);
                Ok(false)
            }
            State::Plain => {
                let (text, ended) = self.block_text();
                out.content.push_str(&text);
                if ended {
                    out.content.push_str(END);
                }
                Ok(ended)
            }
            State::Name => {
                let Some(at) = self.specials.find(&self.buf, TOOL_JSON) else {
                    let text = self.buf.text.as_str();
                    if text[..text.len() - partial_suffix(text, TOOL_JSON)].contains(['<', '\n']) {
                        self.unnamed_block(out);
                        return Ok(true);
                    }
                    return Ok(false);
                };
                let name = self.buf.text[..at].to_owned();
                if name.is_empty() || name.contains(['<', '\n']) {
                    self.unnamed_block(out);
                    return Ok(true);
                }
                self.buf.take_front(at + TOOL_JSON.len());
                self.state = State::Prefix { name };
                Ok(true)
            }
            State::Prefix { name } => {
                let want = prefix(&name);
                if self.buf.text.starts_with(&want) {
                    self.buf.take_front(want.len());
                    self.state = State::Args { name };
                    Ok(true)
                } else if want.starts_with(&self.buf.text) {
                    Ok(false)
                } else {
                    Err(self.bad_call(&name, through_mismatch(&want, &self.buf.text)))
                }
            }
            State::Args { name } => match value_end(&self.buf.text, false) {
                invalid @ ValueEnd::Invalid(_) => {
                    let found = invalid.fault(&self.buf.text);
                    Err(self.bad_call(&name, &found))
                }
                ValueEnd::Incomplete => Ok(false),
                ValueEnd::Complete(end) => {
                    let raw = self.buf.text[..end].to_owned();
                    let args = match serde_json::from_str::<Value>(&raw) {
                        Ok(v @ Value::Object(_)) => v.to_string(),
                        _ => return Err(self.bad_call(&name, raw.trim())),
                    };
                    self.buf.take_front(end);
                    self.state = State::Close { name, args, raw };
                    Ok(true)
                }
            },
            State::Close { name, args, .. } => {
                let want = format!("}}{END}");
                if self.buf.text.starts_with('}') && self.specials.at(&self.buf, 1, END) {
                    self.buf.take_front(want.len());
                    out.calls.push(ToolCall {
                        index: self.calls,
                        name,
                        arguments: args,
                    });
                    self.calls += 1;
                    self.state = State::Idle;
                    Ok(true)
                } else if held(&want, &self.buf.text) {
                    Ok(false)
                } else {
                    Err(self.bad_call(&name, through_mismatch(&want, &self.buf.text)))
                }
            }
        }
    }

    /// [`InklingScan::plain_block`] for a header that no function name follows, counted.
    fn unnamed_block(&mut self, out: &mut Scanned) {
        self.unnamed += 1;
        self.plain_block(out);
    }

    /// The block the header just read opens is no call: its text, from the header to its end tag,
    /// is content as the model wrote it. The block's text is still in the buffer.
    fn plain_block(&mut self, out: &mut Scanned) {
        out.content.push_str(HEADER);
        self.state = State::Plain;
    }

    /// The text of an open block that may be sent: up to its end, which is consumed (`true`), or
    /// all but the tail that could still become it.
    fn block_text(&mut self) -> (String, bool) {
        if let Some(at) = self.specials.find(&self.buf, END) {
            let text = self.buf.take_front(at).text;
            self.buf.take_front(END.len());
            self.state = State::Idle;
            return (text, true);
        }
        let upto = self.buf.text.len() - partial_suffix(&self.buf.text, END);
        (self.buf.take_front(upto).text, false)
    }

    /// Thinking text to its channel.
    fn thinking_text(&self, text: &str, out: &mut Scanned) {
        if self.extract {
            out.reasoning.push_str(text);
        } else {
            out.content.push_str(text);
        }
    }

    /// The call open as of now, once its arguments have begun.
    fn open_call(&self) -> Option<Progress> {
        let (name, args) = match &self.state {
            State::Args { name } => (name, compact_prefix(&self.buf.text)),
            State::Close { name, args, .. } => (name, args.clone()),
            _ => return None,
        };
        (!args.is_empty()).then(|| Progress {
            index: self.calls,
            name: name.clone(),
            args,
        })
    }

    fn bad_call(&self, name: &str, found: &str) -> InklingError {
        InklingError::BadCall {
            index: self.calls,
            name: name.to_owned(),
            found: quote(found),
        }
    }
}

/// The start of `got` through the first codepoint that is not where `want` has the same, or `want`
/// where `got` spells all of it (in ordinary tokens, where a tag's own had to write it): what an
/// error quotes, so every cut of one text quotes the same.
fn through_mismatch<'a>(want: &str, got: &'a str) -> &'a str {
    let at = got
        .char_indices()
        .find(|&(i, c)| !want.get(i..).is_some_and(|w| w.starts_with(c)))
        .map_or(
            got.len(),
            |(i, c)| {
                if i < want.len() { i + c.len_utf8() } else { i }
            },
        );
    &got[..at]
}

/// The body's fixed opening for a call of `name`.
fn prefix(name: &str) -> String {
    format!(
        "{{\"name\":{},\"args\":",
        serde_json::to_string(name).expect("a string is JSON")
    )
}

/// The call this markup spells, as the parts structured output forces: the inverse of
/// [`InklingScan`] — the header, the function's name, `<|content_invoke_tool_json|>`, the body
/// with the arguments as one JSON object of the function's parameters, and the block's end. The
/// header also opens thinking and text blocks, so the call has no opener to watch for and a
/// watched one builds nothing.
pub(crate) fn call_parts(funs: &[Fun<'_>], mode: CallMode) -> Result<Call, Refusal> {
    if mode == CallMode::Watched {
        return Ok(Call::unopened(Vec::new()));
    }
    let parts = call(mode, funs, HEADER, str::to_owned, |f| {
        let mut parts = vec![Part::Text(format!("{TOOL_JSON}{}", prefix(f.name)))];
        // The scan ends the arguments by the JSON value itself: no tag cuts a
        // string.
        parts.extend(f.object(Style::Json)?);
        parts.push(Part::Text(format!("}}{END}")));
        Ok(parts)
    })?;
    Ok(Call::unopened(parts))
}

#[cfg(test)]
mod tests {
    use super::{END, HEADER, TEXT};
    use crate::dsml::{ChatParser, Tools};
    use crate::reasoning::ReasoningFormat;

    /// A header the cut leaves without its block is no text, with calls and
    /// without; one whose block had begun to name a function is content as the
    /// model wrote it. Mutant: `finish_cut` giving `finish` writes the header
    /// into the content.
    #[test]
    fn a_header_the_cut_leaves_bare_is_no_text() {
        let answer = format!("{HEADER}{TEXT}Hi{END}");
        for tools in [Tools::Inkling, Tools::InklingText] {
            for (tail, content) in [
                (HEADER.to_owned(), "Hi".to_owned()),
                (format!("{HEADER}<|content_th"), "Hi".to_owned()),
                (format!("{HEADER}get_wea"), format!("Hi{HEADER}get_wea")),
            ] {
                let mut p =
                    ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(tools.clone()));
                p.try_push(&format!("{answer}{tail}"), &[]).expect("reads");
                p.try_finish_at(true).expect("a cut is no error");
                assert_eq!(p.message().content, content, "{tools:?} {tail:?}");
                assert!(p.message().calls.is_empty(), "{tools:?} {tail:?}");
            }
        }
    }
}
