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
use crate::constrain::{Call, CallMode, Ends, Fun, Part, Refusal, Style, call};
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
    // The scan cuts the call at the first close.
    let inside = Style::JsonInMarkup(Ends {
        close: CALL_CLOSE,
        never: &[],
    });
    let body = call(mode, funs, "{\"name\":\"", str::to_owned, |f| {
        let mut parts = vec![Part::Text("\",\"arguments\":".to_owned())];
        parts.extend(f.object(inside)?);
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

    /// Ergo's control tokens, one id each, as its vocabulary holds them: the reasoning span's
    /// tags, the call's, and the turn's end.
    const CTRL: [(&str, u32); 5] = [
        ("<ctrl1>", 900),
        ("<ctrl2>", 901),
        (CALL_OPEN, 902),
        (CALL_CLOSE, 903),
        ("<ctrl100>", 904),
    ];

    /// The mock's vocabulary with Ergo's control tokens one special token each.
    struct CtrlTokenizer;

    impl Tokenizer for CtrlTokenizer {
        fn encode(&self, text: &str) -> Vec<u32> {
            match CTRL.iter().find(|&&(tag, _)| tag == text) {
                Some(&(_, id)) => vec![id],
                None => MockTokenizer.encode(text),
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
            MockTokenizer.n_vocab() + CTRL.len()
        }
        fn is_special(&self, id: u32) -> bool {
            CTRL.iter().any(|&(_, i)| i == id) || MockTokenizer.is_special(id)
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

    // The chat parser over Ergo's vocabulary: the tags a tokenizer holds as special ids are markup
    // only where those ids wrote them (`ChatParser::reading_specials`). The tests above read the
    // scan alone; these run the parser the chat route builds, so a call tag read by its text because
    // the parser never handed the scan its tokenizer shows here.

    use crate::callstream::CallPiece;
    use crate::dsml::{ChatParser, MarkupError, Message, Tools};
    use crate::reasoning::{ReasoningFormat, ThinkTags};

    /// The prompt a generation continues: the reasoning span is open.
    const ON: &str = "User<ctrl0>q<ctrl100>\nAssistant<ctrl0><ctrl1>";

    /// What a parser does with a call the token limit cuts, by the route that builds it.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Route {
        /// `streaming_calls`: the fragments of each call as it is read (the chat route's stream).
        Stream,
        /// `keeping_cut_call`: the cut call with the arguments read, no fragments.
        Keep,
        /// Neither: the cut call's text is content.
        Plain,
    }

    fn parser(route: Route) -> ChatParser {
        let tags = ThinkTags {
            open: "<ctrl1>",
            close: "<ctrl2>",
            response: None,
        };
        let p = ChatParser::with_tags(ON, ReasoningFormat::Deepseek, Some(Tools::ErgoCall), tags)
            .reading_specials(&CtrlTokenizer);
        match route {
            Route::Stream => p.streaming_calls(),
            Route::Keep => p.keeping_cut_call(),
            Route::Plain => p,
        }
    }

    /// A generation built of segments, each marked as written by one special token or by ordinary
    /// tokens: the text and the special tokens' (offset, length).
    fn built(segs: &[(&str, bool)]) -> (String, Vec<(usize, usize)>) {
        let (mut text, mut specials) = (String::new(), Vec::new());
        for &(seg, special) in segs {
            if special {
                specials.push((text.len(), seg.len()));
            }
            text.push_str(seg);
        }
        (text, specials)
    }

    /// Where a piece may end: every char boundary of `text` that is not inside a special token's text
    /// (a token arrives whole), the two ends excluded.
    fn boundaries(text: &str, specials: &[(usize, usize)]) -> Vec<usize> {
        (1..text.len())
            .filter(|&c| {
                text.is_char_boundary(c) && specials.iter().all(|&(s, l)| !(c > s && c < s + l))
            })
            .collect()
    }

    /// `(index, name, arguments)` of each call a stream reported, the fragments of one call summed.
    type Streamed = Vec<(usize, String, String)>;

    /// `text` fed to the `route`'s parser in the pieces cut at `cuts`, then ended by the token limit
    /// (`limit`) or on its own: the message, which the sum of every delta equals, and the calls the
    /// stream reported.
    fn chat(
        route: Route,
        text: &str,
        specials: &[(usize, usize)],
        cuts: &[usize],
        limit: bool,
    ) -> Result<(Message, Streamed), MarkupError> {
        let mut p = parser(route);
        let (mut total, mut streamed) = (Message::default(), Streamed::new());
        let mut add = |p: &mut ChatParser, d: Message| {
            total.reasoning.push_str(&d.reasoning);
            total.content.push_str(&d.content);
            total.calls.extend(d.calls);
            for piece in p.take_pieces() {
                match piece {
                    CallPiece::Open { index, name } => {
                        assert_eq!(index, streamed.len(), "calls open once, in order");
                        streamed.push((index, name, String::new()));
                    }
                    CallPiece::Args { index, text } => {
                        let last = streamed.last_mut().expect("a call opened");
                        assert_eq!(last.0, index, "a fragment extends the open call");
                        last.2.push_str(&text);
                    }
                }
            }
        };
        let mut at = 0;
        for end in cuts.iter().copied().chain([text.len()]) {
            let here: Vec<(usize, usize)> = specials
                .iter()
                .filter(|&&(s, _)| s >= at && s < end)
                .map(|&(s, len)| (s - at, len))
                .collect();
            let d = p.try_push(&text[at..end], &here)?;
            add(&mut p, d);
            at = end;
        }
        let d = p.try_finish_at(limit)?;
        add(&mut p, d);
        assert_eq!(&total, p.message(), "the deltas sum to the message");
        Ok((total, streamed))
    }

    /// The calls of `message` as the stream reports them.
    fn closed(message: &Message) -> Streamed {
        message
            .calls
            .iter()
            .map(|c| (c.index, c.name.clone(), c.arguments.clone()))
            .collect()
    }

    /// The chat parser reads the tags Ergo's vocabulary holds as special tokens only where those tokens
    /// wrote them, over every way of cutting the text into one or two pieces. Ordinary tokens spelling
    /// `<ctrl3>` (a user's text echoed, or a model's prose) fake no call, the same characters written
    /// by the special ids do make one, and a `<ctrl4>` in ordinary tokens inside a call's string does
    /// not end it. FAIL-first: with the parser's `reading_specials` leaving the Ergo scan reading by
    /// text (the arm in `dsml.rs` made `{}`), every text here that spells a call in ordinary tokens
    /// reads as one, and the string's `<ctrl4>` ends its call.
    #[test]
    fn the_chat_parser_reads_call_tags_where_their_special_tokens_wrote_them() {
        let call_g = r#"<ctrl3>{"name":"g","arguments":{}}<ctrl4>"#;
        // The special `<ctrl3>` inside the open span is reasoning, the ordinary spelling after the
        // span is content, the special one makes the call, the `<ctrl4>` in its string is its own.
        let (text, specials) = built(&[
            ("plan ", false),
            (CALL_OPEN, true),
            ("x", false),
            ("<ctrl2>", true),
            ("Hi ", false),
            (call_g, false),
            (" ok", false),
            (CALL_OPEN, true),
            (r#"{"name":"f","arguments":{"s":"<ctrl4>"}}"#, false),
            (CALL_CLOSE, true),
            ("tail", false),
        ]);
        let b = boundaries(&text, &specials);
        let mut chunkings = vec![vec![]];
        chunkings.extend(b.iter().map(|&a| vec![a]));
        for (i, &a) in b.iter().enumerate() {
            chunkings.extend(b[i + 1..].iter().map(|&c| vec![a, c]));
        }
        assert_eq!(chunkings.len(), 1 + b.len() + b.len() * (b.len() - 1) / 2);
        let want = Message {
            reasoning: format!("plan {CALL_OPEN}x"),
            content: format!("Hi {call_g} oktail"),
            calls: vec![ToolCall {
                index: 0,
                name: "f".to_owned(),
                arguments: format!(r#"{{"s":"{CALL_CLOSE}"}}"#),
            }],
        };
        for route in [Route::Stream, Route::Keep, Route::Plain] {
            for cuts in &chunkings {
                let (got, streamed) = chat(route, &text, &specials, cuts, false)
                    .unwrap_or_else(|e| panic!("{route:?} {cuts:?}: {e}"));
                assert_eq!(got, want, "{route:?} {cuts:?}");
                if route == Route::Stream {
                    assert_eq!(streamed, closed(&want), "{route:?} {cuts:?}");
                }
            }
        }

        // The ordinary spellings alone, after a special `<ctrl2>`: content, never a call, and no
        // call left open for the end of the generation to refuse, cut or not.
        let ordinary = format!("see {call_g} then {CALL_OPEN}{{\"name\":\"h\"");
        let ordinary_open = format!("{CALL_OPEN}{{\"name\":\"g\",\"arguments\":{{}}}}");
        for (what, segs) in [
            (
                "all ordinary",
                vec![("<ctrl2>", true), (ordinary.as_str(), false)],
            ),
            (
                "a special close after an ordinary open",
                vec![
                    ("<ctrl2>", true),
                    (ordinary_open.as_str(), false),
                    (CALL_CLOSE, true),
                    (" end", false),
                ],
            ),
        ] {
            let (text, specials) = built(&segs);
            let b = boundaries(&text, &specials);
            let want = text["<ctrl2>".len()..].to_owned();
            let mut chunkings = vec![vec![]];
            chunkings.extend(b.iter().map(|&a| vec![a]));
            for (i, &a) in b.iter().enumerate() {
                chunkings.extend(b[i + 1..].iter().map(|&c| vec![a, c]));
            }
            for limit in [false, true] {
                for cuts in &chunkings {
                    let (got, streamed) = chat(Route::Stream, &text, &specials, cuts, limit)
                        .unwrap_or_else(|e| panic!("{what} {cuts:?} limit {limit}: {e}"));
                    assert_eq!(got.content, want, "{what} {cuts:?} limit {limit}");
                    assert!(got.calls.is_empty(), "{what} {cuts:?} limit {limit}");
                    assert!(streamed.is_empty(), "{what} {cuts:?} limit {limit}");
                }
            }
        }

        // A special `<ctrl3>` opens a call that an ordinary `<ctrl4>` does not close: the generation
        // that ends on its own inside it is the named error, under every cut.
        let body = r#"{"name":"g","arguments":{}}"#;
        let (text, specials) = built(&[
            ("<ctrl2>", true),
            (CALL_OPEN, true),
            (body, false),
            (CALL_CLOSE, false),
        ]);
        let want = ErgoCallError::Unterminated {
            index: 0,
            text: format!("{CALL_OPEN}{body}{CALL_CLOSE}"),
        };
        let mut b = boundaries(&text, &specials);
        b.insert(0, 0);
        for &a in &b {
            let cuts: Vec<usize> = (a > 0).then_some(a).into_iter().collect();
            let got = chat(Route::Stream, &text, &specials, &cuts, false)
                .expect_err("a call left open is an error");
            assert_eq!(got, MarkupError::Ergo(want.clone()), "cut {cuts:?}");
        }
    }

    /// A call the token limit cuts (`try_finish_at(true)`), at every position of a generation: the
    /// reasoning, the content, a call closed and a call cut. From the module's doc: once the cut call's
    /// name and the start of its `arguments` object are read, the answer holds that call with the
    /// compact JSON of the object so far, a prefix of what the call would have closed with; before that
    /// the call's text is content, as the default parser (no `keeping_cut_call`) gives it for every cut.
    /// The fragments a stream reported sum, per call, to the arguments the answer holds. A generation
    /// that ends on its own at the same position is the named error. Read under every chunking.
    #[test]
    fn a_call_the_token_limit_cut_keeps_its_arguments_read_or_is_content() {
        let args = r#"{"text":"서울 \"q\"","n":[1,2.5,null],"ok":true}"#;
        let body = format!(r#"{{"name":"save_note","arguments":{args}}}"#);
        let head = r#"{"name":"save_note","arguments":{"#.len();
        let (text, specials) = built(&[
            ("think", false),
            ("<ctrl2>", true),
            ("Hi ", false),
            (CALL_OPEN, true),
            (&body, false),
            (CALL_CLOSE, true),
            (CALL_OPEN, true),
            (&body, false),
        ]);
        // The two calls: where each opens (its `<ctrl3>`), where its body starts, where its close
        // ends (none for the call the limit cuts).
        let (o0, o1) = (
            text.find(CALL_OPEN).unwrap(),
            text.rfind(CALL_OPEN).unwrap(),
        );
        let ends = [
            Some(text.find(CALL_CLOSE).unwrap() + CALL_CLOSE.len()),
            None,
        ];
        let opens = [o0, o1];
        let span_end = "think".len();
        // The arguments read of each call while it is open, as long as they are: never shorter than
        // at the position before.
        let mut read = [0usize; 2];
        let mut positions = boundaries(&text, &specials);
        positions.push(text.len());
        for &n in &positions {
            let part = &text[..n];
            let here: Vec<(usize, usize)> = specials
                .iter()
                .copied()
                .filter(|&(s, l)| s + l <= n)
                .collect();
            // The oracle, from the generation's layout: a call is closed once its `<ctrl4>` is
            // read, open from its `<ctrl3>` to there.
            let state = |i: usize| {
                if n < opens[i] + CALL_OPEN.len() {
                    None
                } else if ends[i].is_some_and(|e| n >= e) {
                    Some(None)
                } else {
                    Some(Some(n - opens[i] - CALL_OPEN.len()))
                }
            };
            let open_call = (0..2).find(|&i| matches!(state(i), Some(Some(_))));
            let after_span = span_end + "<ctrl2>".len();
            // The content outside the calls is the "Hi " between the span and the first call.
            let content_end = n.min(o0);
            let mut want_content = if content_end > after_span {
                text[after_span..content_end].to_owned()
            } else {
                String::new()
            };
            let kept = |i: usize| state(i).flatten().is_some_and(|rel| rel >= head);
            if let Some(i) = open_call.filter(|&i| !kept(i)) {
                want_content.push_str(&part[opens[i]..]);
            }
            let want_reasoning = &part[..n.min(span_end)];

            let (base, streamed) = chat(Route::Stream, part, &here, &[], true)
                .unwrap_or_else(|e| panic!("cut at {n}: {e}"));
            assert_eq!(base.reasoning, want_reasoning, "cut at {n}");
            assert_eq!(base.content, want_content, "cut at {n}");
            // Every call the answer holds: the closed ones whole, the cut one by its arguments.
            let want_calls = (0..2).filter(|&i| match state(i) {
                Some(None) => true,
                Some(Some(_)) => kept(i),
                None => false,
            });
            assert_eq!(
                base.calls.iter().map(|c| c.index).collect::<Vec<_>>(),
                want_calls.collect::<Vec<_>>(),
                "cut at {n}"
            );
            for c in &base.calls {
                assert_eq!(c.name, "save_note", "cut at {n}");
                if state(c.index) == Some(None) {
                    assert_eq!(c.arguments, args, "cut at {n}: a closed call");
                } else {
                    assert!(
                        args.starts_with(&c.arguments),
                        "cut at {n}: {:?} is no prefix of the arguments",
                        c.arguments
                    );
                }
            }
            // The fragments sum to the arguments, per call, and name the calls the answer holds.
            assert_eq!(streamed, closed(&base), "cut at {n}");

            // The progress of the cut call never shrinks, starts at the object's `{` and is the
            // whole object once that is read.
            if let Some(i) = open_call.filter(|&i| kept(i)) {
                let call = base.calls.iter().find(|c| c.index == i).expect("kept");
                assert!(call.arguments.len() >= read[i], "cut at {n}");
                read[i] = call.arguments.len();
                let rel = n - opens[i] - CALL_OPEN.len();
                if rel == head {
                    assert_eq!(call.arguments, "{", "cut at {n}");
                }
                if rel >= head - 1 + args.len() {
                    assert_eq!(call.arguments, args, "cut at {n}");
                }
            }

            // The same under every chunking and for the parsers that do not stream.
            let mut cuts_all = vec![vec![]];
            let b = boundaries(part, &here);
            cuts_all.push(b.clone());
            cuts_all.extend(b.iter().map(|&a| vec![a]));
            for cuts in &cuts_all {
                let (m, st) = chat(Route::Stream, part, &here, cuts, true)
                    .unwrap_or_else(|e| panic!("cut at {n}, pieces {cuts:?}: {e}"));
                assert_eq!((&m, &st), (&base, &streamed), "cut at {n}, pieces {cuts:?}");
                let (m, _) = chat(Route::Keep, part, &here, cuts, true)
                    .unwrap_or_else(|e| panic!("cut at {n}, pieces {cuts:?}: {e}"));
                assert_eq!(m, base, "keeping, cut at {n}, pieces {cuts:?}");
            }
            // The default parser keeps no cut call: its text is content, the closed calls stay.
            let (plain, _) =
                chat(Route::Plain, part, &here, &[], true).unwrap_or_else(|e| panic!("{n}: {e}"));
            let mut plain_content = want_content.clone();
            if let Some(i) = open_call.filter(|&i| kept(i)) {
                plain_content.push_str(&part[opens[i]..]);
            }
            assert_eq!(plain.content, plain_content, "plain, cut at {n}");
            assert_eq!(
                plain.calls.len(),
                (0..2).filter(|&i| state(i) == Some(None)).count(),
                "plain, cut at {n}"
            );

            // The generation that ends on its own at this position, inside a call, is the error
            // naming the call and its text; elsewhere it parses as the cut one does.
            for route in [Route::Stream, Route::Keep, Route::Plain] {
                match (chat(route, part, &here, &[], false), open_call) {
                    (Err(e), Some(i)) => assert_eq!(
                        e,
                        MarkupError::Ergo(ErgoCallError::Unterminated {
                            index: i,
                            text: part[opens[i]..].to_owned(),
                        }),
                        "{route:?}, ended at {n}"
                    ),
                    (Ok((m, _)), None) => assert_eq!(m, base, "{route:?}, ended at {n}"),
                    (got, open) => {
                        panic!("{route:?}, ended at {n}: {got:?} with open call {open:?}")
                    }
                }
            }
        }
        assert_eq!(
            read,
            [args.len(); 2],
            "both calls were read to their last byte"
        );

        // A tail that ordinary tokens spell like the start of the close is held back, never sent and
        // taken back: the fragments still sum to the arguments the cut answer holds, a prefix of the
        // text.
        let tail = r#"{"name":"f","arguments":{"a":"x<ctr"#;
        let (text, specials) = built(&[("<ctrl2>", true), (CALL_OPEN, true), (tail, false)]);
        let mut cuts_all = vec![vec![]];
        cuts_all.extend(boundaries(&text, &specials).into_iter().map(|a| vec![a]));
        for cuts in &cuts_all {
            let (m, streamed) = chat(Route::Stream, &text, &specials, cuts, true)
                .unwrap_or_else(|e| panic!("pieces {cuts:?}: {e}"));
            assert_eq!(m.calls.len(), 1, "pieces {cuts:?}");
            assert!(
                tail[tail.find("{\"a\"").unwrap()..].starts_with(&m.calls[0].arguments),
                "pieces {cuts:?}: {:?}",
                m.calls[0].arguments
            );
            assert_eq!(streamed, closed(&m), "pieces {cuts:?}");
        }
    }
}
