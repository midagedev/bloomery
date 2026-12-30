//! DSML tool calls for the V4.1 chat template, and the parser that turns one
//! generation into `reasoning_content`, `content` and `tool_calls` under the
//! tool-call markup its template teaches ([`ToolFormat`]: DSML here, GLM's and
//! Solar-Open's in [`crate::glmxml`], Hermes' in [`crate::hermes`], Qwen3-Coder's in
//! [`crate::qwenxml`], Mistral's in [`crate::mistral`], ERNIE 5.5's in [`crate::erniexml`],
//! Amazon Ergo's in [`crate::ergocall`]).
//!
//! The markup is the template's own (its `tools_header` and the assistant
//! `tool_calls` branch), in one of two spellings ([`Spelling`]):
//!
//! ```text
//! \n\n<｜DSML｜tool_calls>                     spaced: <｜DSML｜ calls>
//! <｜DSML｜invoke name="NAME">                 spaced: <｜DSML｜ invoke name="NAME">
//! <｜DSML｜parameter name="KEY" string="true">RAW TEXT</｜DSML｜parameter>
//! <｜DSML｜parameter name="KEY" string="false">JSON</｜DSML｜parameter>
//! </｜DSML｜invoke>
//! </｜DSML｜tool_calls>
//! ```
//!
//! The spaced tags (V4.1's) carry a space after the DSML token (`parameter` likewise),
//! and their block is `calls`, not `tool_calls`. A scan reads the one spelling it is
//! given, never both.
//!
//! Only text after the think span is scanned: DSML inside reasoning is reasoning.
//! A call is emitted when its `</｜DSML｜invoke>` arrives. Arguments become a JSON
//! object in parameter order, serialized to a string; a `string="false"` value that
//! is not valid JSON is kept as a JSON string. Markup that does not parse, and a
//! block still open when the stream ends, go to `content` as the raw text.
//!
//! The call a scan has opened and not closed is reported as it is read
//! ([`Scanned::open`]): its name once the opening tag is whole, and the arguments
//! read so far, a prefix of the arguments the call closes with
//! ([`crate::callstream`]). The chat parser's scan reads only the text each push
//! adds (`DsmlScan::push_stream`) and reports only the arguments it adds.
//!
//! Every decision depends on the text only, never on how it was cut into pieces,
//! so a stream and a whole response parse to the same message. A parser that
//! streams its calls ([`ChatParser::streaming_calls`]) differs in one thing:
//! DSML that stops being a call after its name went out is an error, not content.

use jinja::{ChatTemplate, TemplateError};
use serde_json::{Map, Value, json};

use crate::callstream::{
    self, Advance, Args, CallPiece, Progress, Reading, Streamer, find_from, held, read_value,
};
use crate::constrain::{
    Arg, Call, CallMode, Ends, Fun, Leaf, Order, Part, Refusal, Style, Undeclared, any_start, call,
    grouped, is_text, leaves, spaced_value, value,
};
use crate::engine::Tokenizer;
use crate::ergocall::{self, ErgoCallError, ErgoScan};
use crate::erniexml::{ErnieScan, ErnieXmlError};
use crate::glmxml::{self, ArgTypes, KvError, KvScan, KvSpelling};
use crate::hermes::{self, HermesError, HermesScan};
use crate::inkling::{InklingError, InklingScan};
use crate::mistral::{self, MistralError, MistralScan};
use crate::qwenxml::{self, Framing, ParamKinds, QwenScan, QwenXmlError};
use crate::reasoning::{
    Marked, ReasoningFormat, SpecialTags, Split, ThinkSplit, ThinkTags, partial_suffix,
};

/// The template's `dsml_token`.
pub const DSML: &str = "｜DSML｜";

/// How a scan that reads its token by where it stands ([`DsmlScan::read_specials`]) holds the ones the
/// special token wrote: the scan's tags are spelled with it, so [`DSML`] in ordinary tokens matches none
/// of them. Noncharacters, which no text for interchange holds; one a model writes is read as U+FFFD, so
/// ordinary tokens cannot spell this either.
const WRITTEN: &str = "\u{FDD0}DSML\u{FDD0}";
const WRITTEN_END: char = '\u{FDD0}';

/// `text` with each [`DSML`] a special token wrote, at `specials`, as [`WRITTEN`].
pub(crate) fn written(text: &str, specials: &[(usize, usize)]) -> String {
    let ordinary = |text: &str| text.replace(WRITTEN_END, "\u{FFFD}");
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for &(at, len) in specials {
        if text.get(at..at + len) == Some(DSML) {
            out.push_str(&ordinary(&text[from..at]));
            out.push_str(WRITTEN);
            from = at + len;
        }
    }
    out.push_str(&ordinary(&text[from..]));
    out
}

/// The block opener `text` as [`written`] spells it, where `text` is DSML's.
pub(crate) fn written_opener(text: &str) -> Option<&'static str> {
    [Spelling::Joined, Spelling::Spaced]
        .into_iter()
        .find(|s| s.tags().calls_open == text)
        .map(|s| s.written().calls_open)
}
const SEPARATOR: &str = "\n\n";

/// How a DSML template spells its tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spelling {
    /// The word follows the token: `<｜DSML｜tool_calls>`, `<｜DSML｜invoke …>`,
    /// `<｜DSML｜parameter …>` (DeepSeek-V4's).
    Joined,
    /// A space follows the token, and the block is `calls`: `<｜DSML｜ calls>`,
    /// `<｜DSML｜ invoke …>`, `<｜DSML｜ parameter …>` (DeepSeek-V4.1's).
    Spaced,
}

/// The tags of one [`Spelling`].
#[derive(Debug)]
struct Tags {
    /// The block's opening with the blank line the template puts before it.
    separated_open: &'static str,
    calls_open: &'static str,
    calls_close: &'static str,
    invoke_open: &'static str,
    invoke_close: &'static str,
    param_open: &'static str,
    param_close: &'static str,
}

/// The tags of the token `$dsml` and the block, call and parameter words `$calls`, `$invoke` and `$param`.
macro_rules! tags {
    ($dsml:literal, $calls:literal, $invoke:literal, $param:literal) => {
        Tags {
            separated_open: concat!("\n\n<", $dsml, $calls, ">"),
            calls_open: concat!("<", $dsml, $calls, ">"),
            calls_close: concat!("</", $dsml, $calls, ">"),
            invoke_open: concat!("<", $dsml, $invoke, " name=\""),
            invoke_close: concat!("</", $dsml, $invoke, ">"),
            param_open: concat!("<", $dsml, $param, " name=\""),
            param_close: concat!("</", $dsml, $param, ">"),
        }
    };
}

static JOINED_TAGS: Tags = tags!("｜DSML｜", "tool_calls", "invoke", "parameter");
static SPACED_TAGS: Tags = tags!("｜DSML｜", " calls", " invoke", " parameter");
/// The same with [`WRITTEN`] for the token.
static JOINED_WRITTEN: Tags = tags!("\u{FDD0}DSML\u{FDD0}", "tool_calls", "invoke", "parameter");
static SPACED_WRITTEN: Tags = tags!("\u{FDD0}DSML\u{FDD0}", " calls", " invoke", " parameter");

impl Spelling {
    fn tags(self) -> &'static Tags {
        match self {
            Spelling::Joined => &JOINED_TAGS,
            Spelling::Spaced => &SPACED_TAGS,
        }
    }

    /// The same tags where the special token wrote theirs ([`WRITTEN`]).
    fn written(self) -> &'static Tags {
        match self {
            Spelling::Joined => &JOINED_WRITTEN,
            Spelling::Spaced => &SPACED_WRITTEN,
        }
    }

    /// The spelling a template `source` that spells the DSML token writes, as
    /// llama.cpp reads it: spaced when the block's opener is built as
    /// `… ' calls>` (single or double quotes), else joined.
    #[must_use]
    pub fn of_template(source: &str) -> Spelling {
        if source.contains("' calls>") || source.contains("\" calls>") {
            Spelling::Spaced
        } else {
            Spelling::Joined
        }
    }
}

/// What a template builds after `dsml_token + '`, joined and spaced.
const RESPELL: [[&str; 2]; 3] = [
    ["dsml_token + 'tool_calls", "dsml_token + ' calls"],
    ["dsml_token + 'invoke", "dsml_token + ' invoke"],
    ["dsml_token + 'parameter", "dsml_token + ' parameter"],
];

/// A chat template `source` with its DSML tags spelled as `to`, and nothing else
/// changed: the way a model's own encoder writes them, which its GGUF's template may
/// not (the V4.1 files carry V4's). `Ok(None)`: the template spells no DSML tag, or
/// spells `to` already. An error: it spells the other spelling in a form this does
/// not read.
pub fn respell(source: &str, to: Spelling) -> Result<Option<String>, TemplateError> {
    if !source.contains(DSML) || Spelling::of_template(source) == to {
        return Ok(None);
    }
    let (from, into) = match to {
        Spelling::Spaced => (0, 1),
        Spelling::Joined => (1, 0),
    };
    // Every use of the token must be one this rewrites: what is left once the token's
    // definition and the rewritten forms are taken out names it nowhere, so no tag is left
    // in the other spelling.
    let mut unread = source.replace(format!("set dsml_token = '{DSML}'").as_str(), "");
    let mut out = source.to_owned();
    for pair in RESPELL {
        unread = unread.replace(pair[from], "");
        out = out.replace(pair[from], pair[into]);
    }
    if unread.contains("dsml_token")
        || unread.contains(DSML)
        || out == source
        || Spelling::of_template(&out) != to
    {
        return Err(TemplateError(format!(
            "the chat template spells its DSML tags in a form this server cannot respell as {to:?}"
        )));
    }
    Ok(Some(out))
}

/// One parsed call. `index` counts calls in the generation from 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub index: usize,
    pub name: String,
    /// A JSON object, as text (OpenAI's `function.arguments`).
    pub arguments: String,
}

/// What a scan step produced.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Scanned {
    pub content: String,
    pub calls: Vec<ToolCall>,
    /// The reasoning the scan itself split out (Muse Spark's `to=self`
    /// span; empty for the scans that leave the split to the think tags).
    pub reasoning: String,
    /// The call the scan has opened and not closed, once its name is read
    /// ([`Progress`]).
    pub open: Option<Progress>,
    /// For a scan that streams by its own cursor, the call text it read this
    /// step, in order ([`Advance`]). `None` for a scan whose `calls` and
    /// `open` are the whole state.
    pub(crate) advances: Option<Vec<Advance>>,
    /// The last of `calls` is one a cut left open, its arguments as far as they
    /// were read.
    pub(crate) cut_call: bool,
}

impl Scanned {
    /// The text as the model wrote it, [`WRITTEN`] back to [`DSML`]. A step never ends inside one: it came
    /// in one push, and what a scan holds back starts at a tag's `<`.
    fn unmarked(mut self) -> Scanned {
        let back = |text: &mut String| {
            if text.contains(WRITTEN) {
                *text = text.replace(WRITTEN, DSML);
            }
        };
        back(&mut self.content);
        for call in &mut self.calls {
            back(&mut call.name);
            back(&mut call.arguments);
        }
        for advance in self.advances.iter_mut().flatten() {
            if let Advance::Args(p, _) = advance {
                back(&mut p.name);
                back(&mut p.args);
            }
        }
        self
    }

    /// A step of a scan that reads by its own cursor in the whole-state form:
    /// the call `read` holds, as call `index`, is `open`, and no advances.
    pub(crate) fn whole(mut self, read: &Reading, index: usize) -> Scanned {
        self.advances = None;
        self.open = read.progress(index);
        self
    }
}

/// Streaming DSML scanner over the text after the think span.
#[derive(Clone, Debug)]
pub struct DsmlScan {
    spelling: Spelling,
    /// The vocabulary holds [`DSML`] as one special token: a tag is markup only where that token wrote it.
    by_token: bool,
    /// The start of a token's text whose end has not come ([`DsmlScan::push_marked`]).
    cut: Marked,
    tags: &'static Tags,
    /// Inside a block: the text consumed since it opened or since its last call,
    /// which becomes content if the rest does not parse.
    block: Option<String>,
    /// Text not yet decided.
    buf: String,
    calls: usize,
    /// The invoke open at the start of `buf`, as far as it is read.
    read: InvokeRead,
}

/// The attributes that end a parameter's opening tag: a text value, or JSON.
const STRING_TRUE: &str = "\" string=\"true\">";
const STRING_FALSE: &str = "\" string=\"false\">";

impl DsmlScan {
    /// A scan for a block in `spelling`.
    #[must_use]
    pub fn new(spelling: Spelling) -> Self {
        DsmlScan {
            spelling,
            by_token: false,
            cut: Marked::default(),
            tags: spelling.tags(),
            block: None,
            buf: String::new(),
            calls: 0,
            read: InvokeRead::default(),
        }
    }

    /// Reads a tag only where `tok`'s own token wrote its [`DSML`], where that is one special token: the
    /// same characters in ordinary tokens are text, between calls and inside an argument.
    pub(crate) fn read_specials(&mut self, tok: &dyn Tokenizer) {
        self.by_token = SpecialTags::of(tok, &[DSML]).any();
        self.tags = if self.by_token {
            self.spelling.written()
        } else {
            self.spelling.tags()
        };
    }

    /// [`DsmlScan::push_stream`] of text whose special tokens' texts lie at `specials`. A token's text a stop
    /// string's scan holds the end of (its span runs past `piece`) waits for the push that brings it.
    pub(crate) fn push_marked(&mut self, piece: &str, specials: &[(usize, usize)]) -> Scanned {
        if !self.by_token {
            return self.push_stream(piece);
        }
        self.cut.push(piece, specials);
        let len = self.cut.text.len();
        let whole = match self.cut.specials.last() {
            Some(&(at, n)) if at + n > len => at,
            _ => len,
        };
        let ready = self.cut.take_front(whole);
        self.push_stream(&written(&ready.text, &ready.specials))
            .unmarked()
    }

    /// Feeds text.
    pub fn push(&mut self, piece: &str) -> Scanned {
        self.push_stream(piece).whole(&self.read.call, self.calls)
    }

    /// [`DsmlScan::push`] that reads only the text `piece` adds and reports
    /// the open call's new arguments as `advances` instead of its whole text.
    pub(crate) fn push_stream(&mut self, piece: &str) -> Scanned {
        self.buf.push_str(piece);
        let mut out = Scanned {
            advances: Some(Vec::new()),
            ..Scanned::default()
        };
        loop {
            let progressed = match self.block.take() {
                None => self.text_step(&mut out),
                Some(raw) => self.block_step(raw, &mut out),
            };
            if !progressed {
                return out;
            }
        }
    }

    /// Releases what is held at the end of the stream; an open block is content.
    pub fn finish(&mut self) -> Scanned {
        let mut content = self.block.take().unwrap_or_default();
        content.push_str(&std::mem::take(&mut self.buf));
        content.push_str(&std::mem::take(&mut self.cut).text);
        Scanned {
            content,
            ..Scanned::default()
        }
        .unmarked()
    }

    /// Outside a block: sends text up to a block opening or a tail that could
    /// become one. Returns whether a block opened.
    fn text_step(&mut self, out: &mut Scanned) -> bool {
        let tags = self.tags;
        if let Some(at) = self.buf.find(tags.calls_open) {
            let before = &self.buf[..at];
            let (text, sep) = match before.strip_suffix(SEPARATOR) {
                Some(t) => (t, SEPARATOR),
                None => (before, ""),
            };
            out.content.push_str(text);
            self.block = Some(format!("{sep}{}", tags.calls_open));
            self.buf.drain(..at + tags.calls_open.len());
            return true;
        }
        let keep = partial_suffix(&self.buf, tags.separated_open)
            .max(partial_suffix(&self.buf, tags.calls_open));
        let upto = self.buf.len() - keep;
        out.content.push_str(&self.buf[..upto]);
        self.buf.drain(..upto);
        false
    }

    /// Inside a block: takes one invoke or the block's close. Returns whether it
    /// consumed anything.
    fn block_step(&mut self, mut raw: String, out: &mut Scanned) -> bool {
        let tags = self.tags;
        let lead = self.buf.len() - self.buf.trim_start().len();
        let rest = &self.buf[lead..];
        if rest.starts_with(tags.calls_close) {
            self.buf.drain(..lead + tags.calls_close.len());
            return true;
        }
        if rest.starts_with(tags.invoke_open) {
            let advances = out.advances.get_or_insert_default();
            let Some(end) = find_from(rest, &mut self.read.closing, tags.invoke_close) else {
                self.read.advance(rest, tags);
                self.read.call.send(self.calls, advances);
                self.block = Some(raw);
                return false;
            };
            let read = std::mem::take(&mut self.read);
            if let Some((name, arguments)) = parse_invoke(&rest[..end], tags) {
                let call = ToolCall {
                    index: self.calls,
                    name,
                    arguments,
                };
                read.call.close(&call, advances);
                out.calls.push(call);
                self.calls += 1;
                self.buf.drain(..lead + end + tags.invoke_close.len());
                self.block = Some(String::new());
                return true;
            }
            read.call.give_back(advances);
        } else if rest.is_empty()
            || tags.calls_close.starts_with(rest)
            || tags.invoke_open.starts_with(rest)
        {
            self.block = Some(raw);
            return false;
        }
        // Not the template's markup: what the block consumed is text, and the
        // rest is scanned as text again.
        raw.push_str(&self.buf[..lead]);
        self.buf.drain(..lead);
        out.content.push_str(&raw);
        true
    }
}

/// Parses `s`, an `<｜DSML｜invoke name="…">…` up to its `</｜DSML｜invoke>`, in
/// `tags`' spelling: the call's name and arguments, `None` when it is not DSML
/// the template emits.
fn parse_invoke(s: &str, tags: &Tags) -> Option<(String, String)> {
    let body = &s[tags.invoke_open.len()..];
    let name_end = body.find("\">")?;
    let name = &body[..name_end];
    if !is_name(name) {
        return None;
    }
    let mut params: Vec<(String, String)> = Vec::new();
    let mut rest = &body[name_end + 2..];
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let p = rest.strip_prefix(tags.param_open)?;
        let key_end = p.find('"')?;
        let key = &p[..key_end];
        let (is_string, p) = string_attr(&p[key_end..])?;
        let val_end = p.find(tags.param_close)?;
        let value = json_value(&p[..val_end], is_string);
        match params.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => params.push((key.to_owned(), value)),
        }
        rest = &p[val_end + tags.param_close.len()..];
    }
    let fields: Vec<String> = params
        .iter()
        .map(|(k, v)| format!("{}:{v}", callstream::string(k)))
        .collect();
    Some((name.to_owned(), format!("{{{}}}", fields.join(","))))
}

/// Whether `name` may name a call in an invoke's opening tag.
fn is_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['"', '\n', '<'])
}

/// The text after a parameter's name, `p`, read as its opening tag's end:
/// whether the value is text, and the text after the tag.
fn string_attr(p: &str) -> Option<(bool, &str)> {
    p.strip_prefix(STRING_TRUE)
        .map(|v| (true, v))
        .or_else(|| p.strip_prefix(STRING_FALSE).map(|v| (false, v)))
}

/// The invoke a scan has opened and not closed, read from where the last push
/// stopped, the arguments [`parse_invoke`] will close with as a prefix: each
/// complete parameter, and the text of a `string="true"` parameter as it
/// arrives, up to the tail that could still become a tag that ends it.
#[derive(Clone, Debug, Default)]
struct InvokeRead {
    call: Reading,
    stage: InvokeStage,
    /// Where the stage's text starts, in the invoke's text.
    at: usize,
    /// How far the tag that ends the stage has been searched for.
    searched: usize,
    /// How far the invoke's close has been searched for.
    closing: usize,
}

#[derive(Clone, Debug, Default)]
enum InvokeStage {
    /// The call's name, up to the opening tag's `">`.
    #[default]
    Name,
    /// Between parameters.
    Next,
    /// A parameter's name and the rest of its opening tag.
    Key,
    /// The value of the parameter `key`, text or JSON.
    Value { key: String, text: bool },
    /// The text stopped being the template's markup: the close decides.
    Stopped,
}

impl InvokeRead {
    /// Reads `s`, the invoke's text so far (its close not in it), on from
    /// where the last read stopped.
    fn advance(&mut self, s: &str, tags: &Tags) {
        loop {
            let next = match &self.stage {
                InvokeStage::Name => {
                    let start = tags.invoke_open.len();
                    self.searched = self.searched.max(start);
                    let from = self.searched;
                    match find_from(s, &mut self.searched, "\">") {
                        Some(end) if is_name(&s[start..end]) => {
                            self.call.name = Some(s[start..end].to_owned());
                            self.call.args.push('{');
                            self.at = end + 2;
                            InvokeStage::Next
                        }
                        None if !s[from..self.searched].contains(['"', '\n', '<']) => return,
                        _ => InvokeStage::Stopped,
                    }
                }
                InvokeStage::Next => {
                    let tail = &s[self.at..];
                    let rest = tail.trim_start();
                    self.at += tail.len() - rest.len();
                    match rest.strip_prefix(tags.param_open) {
                        Some(p) => {
                            self.at = s.len() - p.len();
                            self.searched = self.at;
                            InvokeStage::Key
                        }
                        None if held(tags.param_open, rest) => return,
                        None => InvokeStage::Stopped,
                    }
                }
                InvokeStage::Key => {
                    let Some(end) = find_from(s, &mut self.searched, "\"") else {
                        return;
                    };
                    let attr = &s[end..];
                    match string_attr(attr) {
                        Some((text, v)) => {
                            let key = s[self.at..end].to_owned();
                            if text {
                                Args::key(&mut self.call.args, &key);
                                self.call.args.push('"');
                            }
                            self.at = s.len() - v.len();
                            self.searched = self.at;
                            InvokeStage::Value { key, text }
                        }
                        None if held(STRING_TRUE, attr) || held(STRING_FALSE, attr) => return,
                        None => InvokeStage::Stopped,
                    }
                }
                InvokeStage::Value { key, text } => {
                    let args = text.then_some(&mut self.call.args);
                    let Some(end) = read_value(
                        s,
                        &mut self.searched,
                        tags.param_close,
                        tags.invoke_close,
                        args,
                    ) else {
                        return;
                    };
                    if *text {
                        self.call.args.push('"');
                    } else {
                        Args::key(&mut self.call.args, key);
                        self.call
                            .args
                            .push_str(&json_value(&s[self.at..end], false));
                    }
                    self.at = end + tags.param_close.len();
                    InvokeStage::Next
                }
                InvokeStage::Stopped => return,
            };
            self.stage = next;
        }
    }
}

/// A parameter value as JSON text: `string="true"` is the raw text, `string="false"`
/// is JSON (kept as a string when it does not parse).
///
/// A [`WRITTEN_END`] the JSON's own escapes spell stays an escape, so no value spells [`WRITTEN`].
fn json_value(raw: &str, is_string: bool) -> String {
    if !is_string
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw.replace(WRITTEN, DSML))
    {
        return v.to_string().replace(WRITTEN_END, "\\ufdd0");
    }
    callstream::string(raw)
}

/// One generation's message, or the part of it one push added.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Message {
    /// `reasoning_content` (empty with [`ReasoningFormat::None`]).
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<ToolCall>,
}

impl Message {
    fn append(&mut self, d: &Message) {
        self.reasoning.push_str(&d.reasoning);
        self.content.push_str(&d.content);
        self.calls.extend(d.calls.iter().cloned());
    }

    /// Nothing to send.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.calls.is_empty()
    }
}

/// Whether a chat request's output is scanned for tool calls: non-empty
/// `tools` and a `tool_choice` other than `"none"` (the template still sees
/// the tools with `"none"`).
pub(crate) fn parses_tools(b: &Map<String, Value>) -> bool {
    b.get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
        && b.get("tool_choice").and_then(Value::as_str) != Some("none")
}

/// The tool-call markup a chat template teaches its model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolFormat {
    /// DSML blocks (`<｜DSML｜tool_calls>`; V4.1's `<｜DSML｜ calls>`), in the template's
    /// [`Spelling`].
    Dsml(Spelling),
    /// Key/value calls: GLM's `<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value>
    /// </tool_call>`, Solar-Open's `<|tool_call:start|>NAME` and
    /// `<|tool_arg:start|>…<|tool_arg:value|>…<|tool_arg:end|>` lines, in the template's
    /// [`KvSpelling`].
    KvMarkup(KvSpelling),
    /// Hermes' `<tool_call>` around one JSON object naming `name` and
    /// `arguments` (Qwen3's markup).
    Hermes,
    /// Qwen3-Coder's `<tool_call>` around `<function=NAME>` and
    /// `<parameter=KEY>` blocks (Qwen3.6's and Qwen3.8's markup), its values
    /// framed as the template renders a call ([`Framing`]).
    QwenXml(Framing),
    /// Muse Spark's recipient protocol: `to=<recipient><|message|>` messages
    /// ended by `<|eom|>`/`<|eot|>`, a `to=<tool>` message's body one ATEM
    /// calls block ([`crate::museatem`]); the `to=self` span is the
    /// reasoning.
    MuseSpark,
    /// Mistral's `[TOOL_CALLS]NAME[ARGS]{json}` (Mistral Large 4's markup),
    /// one per call, no call id.
    Mistral,
    /// Inkling 2's block protocol ([`crate::inkling`]): calls are blocks headed by
    /// the function's name, the thinking a block of its own.
    Inkling,
    /// ERNIE 5.5's XML ([`crate::erniexml`]): a `<ernie:tool_call>` block around
    /// `<invoke name="NAME">` and `<parameter name="KEY">` elements.
    ErnieXml,
    /// Amazon Ergo's JSON ([`crate::ergocall`]): each call one `{"name":…,"arguments":{…}}`
    /// object between `<ctrl3>` and `<ctrl4>`, the calls back to back after the content.
    ErgoCall,
    /// None the server parses: a chat request that asks for tool calls is
    /// refused.
    Unparsed,
}

impl ToolFormat {
    /// The tags of the format's markup. One the vocabulary holds as one special token is markup in a
    /// reply only where that token wrote it ([`ChatParser::reading_specials`]), and in a message's
    /// text a prompt holds it as text ([`crate::guard::Guard::keeping`]).
    pub(crate) fn tags(self) -> Vec<&'static str> {
        match self {
            ToolFormat::Dsml(_) => vec![DSML],
            ToolFormat::KvMarkup(spelling) => spelling.tags(),
            ToolFormat::Hermes => vec![hermes::CALL_OPEN, hermes::CALL_CLOSE],
            ToolFormat::QwenXml(_) => qwenxml::TAGS.to_vec(),
            ToolFormat::MuseSpark => crate::museatem::TAGS.to_vec(),
            ToolFormat::Mistral => mistral::TAGS.to_vec(),
            ToolFormat::Inkling => crate::inkling::TAGS.to_vec(),
            ToolFormat::ErnieXml => crate::erniexml::TAGS.to_vec(),
            ToolFormat::ErgoCall => vec![ergocall::CALL_OPEN, ergocall::CALL_CLOSE],
            ToolFormat::Unparsed => Vec::new(),
        }
    }

    /// Whether the family's reasoning is a span only its own scan reads (a thinking block, a
    /// message to `self`), not a `<think>` span a budget tracker can close.
    pub(crate) fn scans_own_reasoning(self) -> bool {
        matches!(self, ToolFormat::Inkling | ToolFormat::MuseSpark)
    }

    /// The markup the template `source` spells for a call: the key/value
    /// markup's when it spells a [`KvSpelling`]'s call, name and value
    /// openers (GLM's `<tool_call>`, `<arg_key>` and `<arg_value>`; a rendered call says whether each
    /// stands on a line of its own), Qwen3-Coder's
    /// when it spells `<tool_call>`, `<function=` and `<parameter=` (llama.cpp
    /// reads the three spellings), DSML's when it spells the DSML token (in the
    /// spelling [`Spelling::of_template`] reads), Mistral's when it spells
    /// `[TOOL_CALLS]` and `[ARGS]`, else
    /// nothing the source alone can name — a `<tool_call>` template may carry
    /// Hermes' JSON body, which only a rendered call tells apart
    /// ([`ToolFormat::of_chat_template`]). Qwen3-Coder's framing is read from
    /// that rendered call too: the source is parsed and probed here, and a
    /// source that does not render one in either framing is
    /// [`ToolFormat::Unparsed`] (a guessed framing would change a value's
    /// bytes).
    #[must_use]
    pub fn of_template(source: &str) -> ToolFormat {
        ToolFormat::spelled(source, || {
            ChatTemplate::parse(source)
                .ok()
                .and_then(|t| probe_render(&t))
        })
    }

    /// The markup a chat template teaches, read the way llama.cpp's
    /// autoparser reads it: the source's own spellings first (the key/value tags with the lines its
    /// rendered call shows, Qwen3-Coder's with the framing its rendered call shows, the DSML token),
    /// then a rendered assistant call for a template the source cannot type by
    /// spelling — a key/value spelling whose whole call the render holds (Hy4's template
    /// builds its tags from a suffix variable), or Hermes' when some rendered
    /// `<tool_call>`…`</tool_call>` holds a JSON body naming `name` and `arguments`, or Amazon
    /// Ergo's when some rendered `<ctrl3>`…`<ctrl4>` does.
    /// A template whose probe render fails teaches nothing this server parses.
    #[must_use]
    pub fn of_chat_template(t: &ChatTemplate) -> ToolFormat {
        let spelled = ToolFormat::spelled(t.source(), || probe_render(t));
        if spelled != ToolFormat::Unparsed {
            return spelled;
        }
        let Some(rendered) = probe_render(t) else {
            return spelled;
        };
        if let Some(spelling) =
            KvSpelling::of_rendered(&rendered, PROBE_NAME, PROBE_KEY, PROBE_VALUE)
        {
            ToolFormat::KvMarkup(spelling)
        } else if json_call_markup(&rendered, hermes::CALL_OPEN, hermes::CALL_CLOSE) {
            ToolFormat::Hermes
        } else if json_call_markup(&rendered, ergocall::CALL_OPEN, ergocall::CALL_CLOSE) {
            ToolFormat::ErgoCall
        } else {
            spelled
        }
    }

    /// The source's own spelling, `rendered` (a call the template renders, [`probe_render`]) read where the
    /// source spells tags it may lay out in more than one way: the key/value markup's lines, and
    /// Qwen3-Coder's framing.
    fn spelled(source: &str, rendered: impl FnOnce() -> Option<String>) -> ToolFormat {
        // The recipient protocol's two markers, as llama.cpp's template
        // detection reads them (`to=commentary` and `<|eom|>`): Muse Spark's
        // template carries both, and so does Muse Glimmer's.
        if source.contains("to=commentary") && source.contains("<|eom|>") {
            ToolFormat::MuseSpark
        } else if let Some(spelling) = KvSpelling::of_template(source) {
            ToolFormat::KvMarkup(rendered().map_or(spelling, |r| {
                spelling.shown_by(&r, PROBE_NAME, PROBE_KEY, PROBE_VALUE)
            }))
        } else if ::models::ToolFormat::of_template(source) == Some(::models::ToolFormat::QwenXml) {
            rendered()
                .and_then(|r| framing_of(source, &r))
                .map_or(ToolFormat::Unparsed, ToolFormat::QwenXml)
        } else if source.contains(DSML) {
            ToolFormat::Dsml(Spelling::of_template(source))
        } else if ::models::ToolFormat::of_template(source) == Some(::models::ToolFormat::Mistral) {
            ToolFormat::Mistral
        } else if ::models::ToolFormat::of_template(source) == Some(::models::ToolFormat::Inkling) {
            ToolFormat::Inkling
        } else if source.contains(crate::ernie::CALL_OPEN)
            && source.contains(crate::ernie::CALL_CLOSE)
            && source.contains("<invoke name=")
            && source.contains("<parameter name=")
        {
            ToolFormat::ErnieXml
        } else {
            ToolFormat::Unparsed
        }
    }
}

/// The function, parameter and string value of the assistant call the probe renders.
const PROBE_NAME: &str = "get_weather";
const PROBE_KEY: &str = "location";
const PROBE_VALUE: &str = "Seoul";

/// What `t` renders for a conversation whose last turn is an assistant call
/// of `get_weather` with one string argument; `None` when it does not render.
fn probe_render(t: &ChatTemplate) -> Option<String> {
    let mut vars = Map::new();
    vars.insert(
        "messages".into(),
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {
                    "name": PROBE_NAME, "arguments": {PROBE_KEY: PROBE_VALUE},
                }},
            ]},
        ]),
    );
    vars.insert("add_generation_prompt".into(), json!(false));
    vars.insert(
        "tools".into(),
        json!([{"type": "function", "function": {
            "name": PROBE_NAME, "parameters": {
                "type": "object",
                "properties": {PROBE_KEY: {"type": "string"}},
            },
        }}]),
    );
    vars.insert("enable_thinking".into(), json!(true));
    t.render(&vars).ok()
}

/// How the template `source` frames a parameter value, read from `rendered`,
/// the call it renders ([`probe_render`]); `None` when the call is in neither
/// framing. A lines framing whose template opens no think span (the span is
/// read from the source, as llama.cpp reads it: the probe renders no
/// generation prompt, where a template may open one) is
/// [`Framing::Coder`].
fn framing_of(source: &str, rendered: &str) -> Option<Framing> {
    Some(
        match Framing::of_rendered(rendered, PROBE_KEY, PROBE_VALUE)? {
            Framing::Lines if ::models::ReasoningFormat::of_template(source).is_none() => {
                Framing::Coder
            }
            framing => framing,
        },
    )
}

/// Whether a rendered template spells a call as a JSON body between `open` and `close`: some
/// `open`…`close` whose body is a JSON object naming `name` and `arguments`. Hermes' tags are
/// `<tool_call>` and `</tool_call>` (Qwen3's header spells it with placeholders, its assistant
/// branch with the call itself; Qwen3.8's `<function>` body does not match), Amazon Ergo's
/// `<ctrl3>` and `<ctrl4>`.
fn json_call_markup(rendered: &str, open: &str, close: &str) -> bool {
    let mut at = 0;
    while let Some(found) = rendered[at..].find(open) {
        let body = at + found + open.len();
        match rendered[body..].find(close) {
            Some(len) => {
                let inner = rendered[body..body + len].trim();
                if inner.starts_with('{')
                    && inner.ends_with('}')
                    && inner.contains("\"name\"")
                    && inner.contains("\"arguments\"")
                {
                    return true;
                }
                at = body + len;
            }
            None => return false,
        }
    }
    false
}

/// The tool-call scan a parser runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tools {
    /// DSML's markup, in the given spelling.
    Dsml(Spelling),
    /// The key/value markup in the given spelling, typing each argument by the
    /// request's tool schemas.
    KvMarkup(KvSpelling, ArgTypes),
    /// Hermes' markup.
    Hermes,
    /// Qwen3-Coder's markup, its values framed as the template renders them,
    /// typing each parameter by the request's tool schemas.
    QwenXml(Framing, ParamKinds),
    /// Muse Spark's recipient protocol ([`crate::museatem`]), typing each
    /// argument by the request's tool schemas; it keeps the declared names to
    /// collapse doubled `NAME.NAME` invokes for un-namespaced functions.
    MuseSpark(crate::museatem::ToolNames),
    /// Mistral's markup: the model writes the arguments as JSON itself.
    Mistral,
    /// Inkling 2's blocks ([`crate::inkling`]): the scan splits the thinking blocks out itself.
    Inkling,
    /// Inkling 2's blocks for a request that asks for no call: the thinking split as
    /// [`Tools::Inkling`], every other block content as written.
    InklingText,
    /// ERNIE 5.5's XML, typing each argument by the request's tool schemas.
    ErnieXml(ArgTypes),
    /// Amazon Ergo's JSON between `<ctrl3>` and `<ctrl4>`: the model writes the arguments as
    /// JSON itself.
    ErgoCall,
}

#[derive(Clone, Debug)]
enum Scan {
    Dsml(DsmlScan),
    Kv(KvScan),
    Hermes(HermesScan),
    Qwen(QwenScan),
    Recipient(crate::museatem::MuseScan),
    Mistral(MistralScan),
    Inkling(InklingScan),
    Ernie(ErnieScan),
    Ergo(ErgoScan),
}

/// A generation whose tool-call markup does not parse: which scan refused,
/// and its refusal.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MarkupError {
    /// The key/value scan's refusal.
    #[error("{0}")]
    Kv(#[from] KvError),
    /// The Hermes scan's refusal.
    #[error("{0}")]
    Hermes(#[from] HermesError),
    /// The Mistral scan's refusal.
    #[error("{0}")]
    Mistral(#[from] MistralError),
    /// The Inkling scan's refusal.
    #[error("{0}")]
    Inkling(#[from] InklingError),
    /// The Qwen3-Coder scan's refusal.
    #[error("{0}")]
    Qwen(#[from] QwenXmlError),
    /// The ERNIE 5.5 scan's refusal.
    #[error("{0}")]
    Ernie(#[from] ErnieXmlError),
    /// The Amazon Ergo scan's refusal.
    #[error("{0}")]
    Ergo(#[from] ErgoCallError),
    /// A call's arguments were streamed as they were read and the markup does
    /// not end them that way ([`crate::callstream`]).
    #[error(
        "tool call {index} ({name}): its arguments were streamed as read, and the markup does \
         not end them that way (a parameter given twice, or text that stops being the call)"
    )]
    Diverged { index: usize, name: String },
}

impl PartialEq<KvError> for MarkupError {
    /// A key/value refusal equals its own form, so a caller holding the scan's
    /// error and one key/value refusal compares them directly.
    fn eq(&self, other: &KvError) -> bool {
        matches!(self, MarkupError::Kv(e) if e == other)
    }
}

/// The streaming parser for one chat generation.
///
/// With [`ReasoningFormat::None`] and no tools the text passes through unchanged,
/// piece for piece. With tools, the think span is tracked in either format so
/// tool-call markup inside it is never parsed; with `None` the span's text, the
/// tags the model wrote around it included, stays in `content`.
#[derive(Clone, Debug)]
pub struct ChatParser {
    format: ReasoningFormat,
    /// The tags the span is split on, and that [`ReasoningFormat::None`]
    /// writes back around the reasoning.
    tags: ThinkTags,
    /// `None` when neither a split nor a scan is asked for.
    pub(crate) think: Option<ThinkSplit>,
    scan: Option<Scan>,
    /// `Some` for a stream that sends a call as it is read
    /// ([`ChatParser::streaming_calls`]).
    streamer: Option<Streamer>,
    /// The call the last push left open once its name was read.
    open: Option<Progress>,
    /// Whether a call the token limit cuts after its name stays a call
    /// ([`ChatParser::keeping_cut_call`]).
    keep_cut: bool,
    /// The message's last call is one the cut left open.
    cut_call: bool,
    total: Message,
}

impl ChatParser {
    /// A parser for a generation that follows `prompt` (the rendered template).
    /// `tools` turns the DSML scan on, in its spelling.
    #[must_use]
    pub fn new(prompt: &str, format: ReasoningFormat, tools: Option<Spelling>) -> Self {
        ChatParser::with_tools(prompt, format, tools.map(Tools::Dsml))
    }

    /// A parser for a generation that follows `prompt`, scanning for `tools`'
    /// markup when it is `Some`, on `<think>` tags.
    #[must_use]
    pub fn with_tools(prompt: &str, format: ReasoningFormat, tools: Option<Tools>) -> Self {
        ChatParser::with_tags(prompt, format, tools, ThinkTags::THINK)
    }

    /// [`ChatParser::with_tools`] on the span `tags` name.
    #[must_use]
    pub fn with_tags(
        prompt: &str,
        format: ReasoningFormat,
        tools: Option<Tools>,
        tags: ThinkTags,
    ) -> Self {
        // Muse Spark's scan splits its own reasoning (the `to=self` span),
        // so it wants no think split; the others track the span so markup
        // inside it is never parsed.
        let extract = format == ReasoningFormat::Deepseek;
        let split = (extract || tools.is_some())
            && !matches!(
                tools,
                Some(Tools::MuseSpark(_) | Tools::Inkling | Tools::InklingText)
            );
        // Qwen3-Coder's call ends an open span without `</think>`, as
        // llama.cpp's parser for the markup reads it.
        let call_ends_span = matches!(tools, Some(Tools::QwenXml(..)));
        // A prompt that ends in Inkling 2's answer block leaves the model inside it.
        let in_answer = prompt.ends_with(crate::inkling::ANSWER);
        let inkling = |scan: InklingScan| if in_answer { scan.in_answer() } else { scan };
        ChatParser {
            format,
            tags,
            think: split.then(|| {
                let mut t = ThinkSplit::for_prompt_with(prompt, tags);
                if extract {
                    t = t.trimming_after_opened();
                }
                if call_ends_span {
                    t.ending_at(qwenxml::CALL_OPEN)
                } else {
                    t
                }
            }),
            scan: tools.map(|t| match t {
                Tools::Dsml(spelling) => Scan::Dsml(DsmlScan::new(spelling)),
                Tools::KvMarkup(spelling, types) => Scan::Kv(KvScan::new(spelling, types)),
                Tools::Hermes => Scan::Hermes(HermesScan::default()),
                Tools::QwenXml(framing, kinds) => Scan::Qwen(QwenScan::new(kinds, framing)),
                Tools::MuseSpark(names) => Scan::Recipient(crate::museatem::MuseScan::new(names)),
                Tools::Mistral => Scan::Mistral(MistralScan::default()),
                Tools::Inkling => Scan::Inkling(inkling(InklingScan::new(extract))),
                Tools::InklingText => {
                    Scan::Inkling(inkling(InklingScan::new(extract).without_calls()))
                }
                Tools::ErnieXml(types) => Scan::Ernie(ErnieScan::new(types)),
                Tools::ErgoCall => Scan::Ergo(ErgoScan::default()),
            }),
            streamer: None,
            open: None,
            keep_cut: false,
            cut_call: false,
            total: Message::default(),
        }
    }

    /// The same parser, reporting each call as it is read: a push also yields
    /// the [`CallPiece`]s of the calls it opened and extended
    /// ([`ChatParser::take_pieces`]), which concatenate, per call, to the
    /// `arguments` it closes with. A call is announced once its name is read, so
    /// markup that then stops being that call is a [`MarkupError::Diverged`],
    /// where a parser that does not stream gives the text back as content
    /// (DSML) — the fragments already sent cannot be taken back.
    #[must_use]
    pub fn streaming_calls(mut self) -> Self {
        self.streamer = Some(Streamer::default());
        self.keeping_cut_call()
    }

    /// The same parser, answering a generation the token limit cuts inside a call after its name
    /// is read ([`ChatParser::try_finish_at`]) with that call and the arguments read so far,
    /// as llama-server's chat route does. The default gives the call's text back as content,
    /// for an answer whose call shape holds only closed calls.
    #[must_use]
    pub fn keeping_cut_call(mut self) -> Self {
        self.keep_cut = true;
        self
    }

    /// The pieces the pushes since the last call reported; empty for a parser
    /// that does not stream its calls.
    pub fn take_pieces(&mut self) -> Vec<CallPiece> {
        self.streamer
            .as_mut()
            .map(Streamer::take)
            .unwrap_or_default()
    }

    /// The same parser for a template whose markup is `format`: Qwen3-Coder's
    /// drops the whitespace that opens the content when reasoning is split
    /// out, with or without the request's tools, as llama.cpp's parser for
    /// the markup reads it ([`ThinkSplit::trimming_content`]).
    #[must_use]
    pub fn for_template(mut self, format: ToolFormat) -> Self {
        if matches!(format, ToolFormat::QwenXml(_)) && self.format == ReasoningFormat::Deepseek {
            self.think = self.think.take().map(ThinkSplit::trimming_content);
        }
        self
    }

    /// The same parser for a forced tool call that follows the model's own
    /// reasoning ([`crate::constrain::Constraint::follows_reasoning`]): only
    /// the close tag ends the span, so a call opener inside it is reasoning,
    /// as the generation that holds the call until the close reads it.
    #[must_use]
    pub(crate) fn following_reasoning(mut self) -> Self {
        self.think = self.think.take().map(ThinkSplit::ending_only_at_close);
        self
    }

    /// The same parser, its think split and call scan reading their tags
    /// only where their special tokens wrote them, for those `tok` holds as
    /// one special token (`SpecialTags`). The text it is fed then carries
    /// where its special tokens start ([`ChatParser::try_push`]).
    #[must_use]
    pub(crate) fn reading_specials(mut self, tok: &dyn Tokenizer) -> Self {
        self.think = self.think.take().map(|t| t.reading_specials(tok));
        match &mut self.scan {
            Some(Scan::Qwen(q)) => q.read_specials(tok),
            Some(Scan::Hermes(h)) => h.read_specials(tok),
            Some(Scan::Kv(k)) => k.read_specials(tok),
            Some(Scan::Ernie(e)) => e.read_specials(tok),
            Some(Scan::Ergo(e)) => e.read_specials(tok),
            Some(Scan::Recipient(m)) => m.read_specials(tok),
            Some(Scan::Mistral(m)) => m.read_specials(tok),
            Some(Scan::Inkling(i)) => i.read_specials(tok),
            // No DSML tag is one token: `｜DSML｜` inside it is.
            Some(Scan::Dsml(d)) => d.read_specials(tok),
            None => {}
        }
        self
    }

    /// The same parser for a reply that is one JSON document written in Inkling 2's answer block:
    /// every byte is the document's ([`InklingScan::verbatim`]). A parser of any other markup is
    /// returned as it is.
    #[must_use]
    pub(crate) fn verbatim_document(mut self) -> Self {
        self.scan = match self.scan.take() {
            Some(Scan::Inkling(scan)) => Some(Scan::Inkling(scan.verbatim())),
            other => other,
        };
        self
    }

    /// Parses a whole generation.
    #[must_use]
    pub fn parse(
        prompt: &str,
        format: ReasoningFormat,
        tools: Option<Spelling>,
        text: &str,
    ) -> Message {
        let mut p = ChatParser::new(prompt, format, tools);
        let _ = p.push(text);
        let _ = p.finish();
        p.total
    }

    /// Feeds generated text; returns what may be sent now. For a parser with
    /// no scan or the DSML scan, which cannot fail unless it streams its calls
    /// ([`ChatParser::streaming_calls`]); a key/value, Hermes or Qwen parser's caller
    /// uses [`ChatParser::try_push`].
    ///
    /// # Panics
    ///
    /// On markup a key/value, Hermes or Qwen scan refuses, or a streamed call the
    /// markup ends otherwise, naming it.
    pub fn push(&mut self, text: &str) -> Message {
        self.try_push(text, &[])
            .unwrap_or_else(|e| panic!("ChatParser::push on a scan that failed: {e}"))
    }

    /// Releases everything held at the end of the generation; see
    /// [`ChatParser::push`] for which parsers may call it.
    ///
    /// # Panics
    ///
    /// On markup a key/value, Hermes or Qwen scan refuses, or a streamed call the
    /// markup ends otherwise, naming it.
    pub fn finish(&mut self) -> Message {
        self.try_finish()
            .unwrap_or_else(|e| panic!("ChatParser::finish on a scan that failed: {e}"))
    }

    /// Feeds generated text, its special tokens' texts at `specials` (byte
    /// offset and length, ascending); returns what may be sent now, or
    /// the tool-call markup that does not parse.
    pub fn try_push(
        &mut self,
        text: &str,
        specials: &[(usize, usize)],
    ) -> Result<Message, MarkupError> {
        let split = match &mut self.think {
            Some(t) => t.push(text, specials),
            None => Split {
                content: text.to_owned(),
                specials: specials.to_vec(),
                ..Split::default()
            },
        };
        let scanned = match &mut self.scan {
            None => None,
            Some(Scan::Dsml(d)) => Some(d.push_marked(&split.content, &split.specials)),
            Some(Scan::Kv(k)) => Some(k.push_stream(&split.content, &split.specials)?),
            Some(Scan::Hermes(h)) => Some(h.push(&split.content, &split.specials)?),
            Some(Scan::Qwen(q)) => Some(q.push_stream(&split.content, &split.specials)?),
            Some(Scan::Recipient(m)) => Some(m.push_marked(&split.content, &split.specials)),
            Some(Scan::Mistral(m)) => Some(m.push_marked(&split.content, &split.specials)?),
            Some(Scan::Inkling(i)) => Some(i.push_marked(&split.content, &split.specials)?),
            Some(Scan::Ernie(e)) => Some(e.push_stream(&split.content, &split.specials)?),
            Some(Scan::Ergo(e)) => Some(e.push(&split.content, &split.specials)?),
        };
        self.stream(scanned.as_ref())?;
        Ok(self.emit(split, scanned))
    }

    /// Releases everything held at the end of the generation, or names the
    /// tool call still open.
    pub fn try_finish(&mut self) -> Result<Message, MarkupError> {
        self.try_finish_at(false)
    }

    /// [`ChatParser::try_finish`] for a generation that the token limit or a stop string cut
    /// (`cut`) or that ended on its own. llama-server parses the end of the text as the end of the input, so a
    /// cut inside a call is no fault there: its answer holds what was read, and its
    /// `finish_reason` `length` says the generation was cut. The same here, for every scan that
    /// refuses an open call: a call the markup has begun well and the limit cut is content (the
    /// text it consumed, as the DSML scan gives an open block back), or, once its name was read
    /// and the parser keeps it ([`ChatParser::keeping_cut_call`]), a call with the arguments read.
    /// A call that ended without the limit, and markup that already read wrong, stay errors.
    pub fn try_finish_at(&mut self, cut: bool) -> Result<Message, MarkupError> {
        // An open span's tail is reasoning; the scanner has seen none of it.
        let split = self
            .think
            .as_mut()
            .map(ThinkSplit::finish)
            .unwrap_or_default();
        let kept = self.open.as_ref().filter(|_| self.keep_cut && cut);
        // The call the limit cut, for a whole-state scan and for one that reads
        // by its own cursor.
        let (whole, sent) = (kept.map(cut_call), kept.map(cut_close));
        let scanned = match &mut self.scan {
            None => None,
            Some(Scan::Dsml(d)) => {
                let released = d.finish();
                Some(sent.unwrap_or(released))
            }
            Some(Scan::Kv(k)) => Some(ended(k.finish(), KvError::unclosed, cut, sent)?),
            Some(Scan::Hermes(h)) => Some(ended(h.finish(), HermesError::unclosed, cut, whole)?),
            Some(Scan::Mistral(m)) => Some(ended(m.finish(), MistralError::unclosed, cut, whole)?),
            Some(Scan::Inkling(i)) => {
                let released = if cut { i.finish_cut() } else { i.finish() };
                Some(ended(released, InklingError::unclosed, cut, whole)?)
            }
            Some(Scan::Qwen(q)) => Some(ended(q.finish(), QwenXmlError::unclosed, cut, sent)?),
            Some(Scan::Ernie(e)) => {
                let released = if cut { e.finish_cut() } else { e.finish() };
                Some(ended(released, ErnieXmlError::unclosed, cut, sent)?)
            }
            Some(Scan::Ergo(e)) => Some(ended(e.finish(), ErgoCallError::unclosed, cut, whole)?),
            // The scan refuses nothing: it closes a message the stream ends inside as its calls,
            // and reads a cut one as the other scans' cut calls are read here.
            Some(Scan::Recipient(m)) => Some(if cut {
                m.finish_cut(self.keep_cut)
            } else {
                m.finish()
            }),
        };
        self.stream(scanned.as_ref())?;
        Ok(self.emit(split, scanned))
    }

    /// Hands a scan step to the open call and the stream's pieces.
    fn stream(&mut self, scanned: Option<&Scanned>) -> Result<(), MarkupError> {
        let Some(s) = scanned else {
            self.open = None;
            return Ok(());
        };
        let Some(advances) = &s.advances else {
            self.open.clone_from(&s.open);
            return match &mut self.streamer {
                Some(st) => st.step(&s.calls, s.open.as_ref()),
                None => Ok(()),
            };
        };
        for a in advances {
            if let Some(st) = &mut self.streamer {
                st.advance(a)?;
            }
            self.open = match (a, self.open.take()) {
                (Advance::Args(_, true) | Advance::Diverged, _) => None,
                (Advance::Args(p, false), Some(mut open)) if open.index == p.index => {
                    open.args.push_str(&p.args);
                    Some(open)
                }
                (Advance::Args(p, false), _) => Some(p.clone()),
            };
        }
        Ok(())
    }

    /// The blocks the Inkling scan read as content so far because no function name followed
    /// their header ([`InklingScan::unnamed_blocks`]); 0 for every other scan.
    #[must_use]
    pub fn unnamed_blocks(&self) -> usize {
        match &self.scan {
            Some(Scan::Inkling(i)) => i.unnamed_blocks(),
            _ => 0,
        }
    }

    /// Whether the message's last call is one a cut left open
    /// ([`ChatParser::keeping_cut_call`]): the model has not finished asking for it.
    #[must_use]
    pub(crate) fn ends_in_cut_call(&self) -> bool {
        self.cut_call
    }

    /// The message so far.
    #[must_use]
    pub fn message(&self) -> &Message {
        &self.total
    }

    fn emit(&mut self, split: Split, scanned: Option<Scanned>) -> Message {
        let mut d = Message::default();
        // The scan's own reasoning split (Muse Spark's) follows the same
        // route as the think span's, after it.
        let own = scanned.as_ref().map_or("", |s| s.reasoning.as_str());
        match self.format {
            ReasoningFormat::Deepseek => {
                d.reasoning = split.reasoning;
                d.reasoning.push_str(own);
            }
            ReasoningFormat::None => {
                // The span's tags the model wrote; a prompt that opened it wrote the open one.
                if split.opened {
                    d.content.push_str(self.tags.open);
                }
                d.content.push_str(&split.reasoning);
                if split.closed {
                    d.content.push_str(self.tags.close);
                }
                d.content.push_str(own);
            }
        }
        match scanned {
            Some(s) => {
                d.content.push_str(&s.content);
                d.calls = s.calls;
                self.cut_call |= s.cut_call;
            }
            None => d.content.push_str(&split.content),
        }
        self.total.append(&d);
        d
    }
}

/// A scan's end of text. `released` is its release; when the limit cut (`cut`) the generation
/// inside a call it reads as the template's so far (`unclosed`: the text of that call, from the
/// scan's own error), the answer holds what was read of that call instead of its error: the `kept`
/// call (its name read, as [`cut_call`] or [`cut_close`] gives it), else the text it consumed as
/// content.
fn ended<E: Into<MarkupError>>(
    released: Result<Scanned, E>,
    unclosed: fn(&E) -> Option<String>,
    cut: bool,
    kept: Option<Scanned>,
) -> Result<Scanned, MarkupError> {
    let e = match released {
        Err(e) if cut => e,
        released => return released.map_err(Into::into),
    };
    let Some(text) = unclosed(&e) else {
        return Err(e.into());
    };
    Ok(kept.unwrap_or(Scanned {
        content: text,
        ..Scanned::default()
    }))
}

/// The call a cut left open, as the arguments read so far spell it.
fn cut_call(p: &Progress) -> Scanned {
    Scanned {
        calls: vec![ToolCall {
            index: p.index,
            name: p.name.clone(),
            arguments: p.args.clone(),
        }],
        cut_call: true,
        ..Scanned::default()
    }
}

/// [`cut_call`] for a scan that reads by its own cursor: it sent the arguments as it read them,
/// so the stream only closes the call.
fn cut_close(p: &Progress) -> Scanned {
    let close = Progress {
        args: String::new(),
        ..p.clone()
    };
    Scanned {
        advances: Some(vec![Advance::Args(close, true)]),
        ..cut_call(p)
    }
}

impl ToolFormat {
    /// The call in this format's markup: the inverse of the format's scan,
    /// or a 501 refusal for markup no scan here reads. Forced, the parts
    /// write the call from its opener on; watched, they follow the opener a
    /// `tool_choice: auto` reply is watched for, which the call names apart
    /// (`None` for Muse Spark, whose recipient slot names the answer's
    /// channels as well as a tool).
    pub(crate) fn call_parts(self, funs: &[Fun<'_>], mode: CallMode) -> Result<Call, Refusal> {
        match self {
            ToolFormat::Hermes => hermes::call_parts(funs, mode),
            ToolFormat::QwenXml(framing) => qwenxml::call_parts(framing, funs, mode),
            ToolFormat::KvMarkup(spelling) => glmxml::call_parts(spelling, funs, mode),
            ToolFormat::Dsml(spelling) => call_parts(spelling, funs, mode),
            ToolFormat::MuseSpark => crate::museatem::call_parts(funs, mode),
            ToolFormat::Mistral => mistral::call_parts(funs, mode),
            ToolFormat::Inkling => crate::inkling::call_parts(funs, mode),
            ToolFormat::ErnieXml => crate::erniexml::call_parts(funs, mode),
            ToolFormat::ErgoCall => ergocall::call_parts(funs, mode),
            ToolFormat::Unparsed => Err(Refusal {
                message: "the chat template's tool-call markup has no inverse in this server: \
                          send the request without tool_choice \"required\" or a named function"
                    .to_owned(),
                unsupported: true,
                outside_subset: false,
                field: None,
            }),
        }
    }
}

/// The call this markup spells, as the parts structured output forces: the
/// inverse of [`DsmlScan`]. One `invoke` block with a `parameter` block per
/// parameter in the schema's order, `string="true"` around a text value (raw)
/// and `string="false"` around any other (JSON), in the template's spelling.
/// The opener is the tool_calls block's opening tag. Watched, the block holds
/// one invoke after another, each held to its schema, until the model closes
/// it (the template writes a conversation's calls in one block).
pub(crate) fn call_parts(
    spelling: Spelling,
    funs: &[Fun<'_>],
    mode: CallMode,
) -> Result<Call, Refusal> {
    let t = spelling.tags();
    // An invoke's body ends with the line feed after its close, so the close
    // and the line feed are one text and tokenise as the prompt that holds
    // the call does; what follows an invoke opens with no line feed.
    let open = format!("\n{}", t.invoke_open);
    let close = t.calls_close.to_owned();
    let parts = match mode {
        CallMode::Forced => call(mode, funs, &open, str::to_owned, |f| {
            let mut parts = body(t, f)?;
            parts.push(Part::Text(close.clone()));
            Ok(parts)
        })?,
        // After an invoke the model closes the block or opens another.
        CallMode::Watched => grouped(funs, [&open, t.invoke_open, &close], str::to_owned, |f| {
            body(t, f)
        })?,
    };
    Ok(Call::opened(t.calls_open, mode, parts))
}

/// One invoke's own text, after its function's name: a `parameter` block per
/// parameter as the object rule writes them — the required ones, in the
/// schema's order, then the optional ones, each of which may be left out
/// (`string="true"` around a text value, `string="false"` around any other)
/// — the template's own empty line for a call that writes no parameter at
/// all, and the invoke's close with the line feed after it. The attribute says
/// which of the two a value is, so a widened value that may be either is written
/// as either.
fn body(t: &'static Tags, f: &Fun<'_>) -> Result<Vec<Part>, Refusal> {
    // The scan cuts the invoke at its close before it reads a value.
    let ends = Ends {
        close: t.param_close,
        never: std::slice::from_ref(&t.invoke_close),
    };
    let (raw, json) = (Style::Raw(ends), Style::JsonInMarkup(ends));
    // What stands after a parameter's name up to its `string` attribute, and,
    // after `lead`, that attribute (whether the value is text), the value and
    // the parameter's close.
    let attribute = "\" string=\"";
    let valued = |lead: &str, text: bool, value: Vec<Part>| {
        let mut parts = vec![Part::Text(format!("{lead}{text}\">"))];
        parts.extend(value);
        parts.push(Part::Text(format!("{}\n", t.param_close)));
        parts
    };
    // A widened value after its name, each way it may be written.
    let either = |a: &Arg<'_>| -> Result<Vec<Part>, Refusal> {
        let mut all = Vec::new();
        leaves(&a.schema, a.path.clone(), a.fit, &mut all);
        let mut ways = Vec::new();
        for leaf in all.iter().filter(|leaf| leaf.is_text() || leaf.is_any()) {
            ways.push(valued("", true, leaf.parts(raw, a.fit)?));
        }
        if !all.iter().all(Leaf::is_text_alone) {
            ways.push(valued("", false, value(&a.schema, json, &a.path, a.fit)?));
        }
        Ok(if ways.len() == 1 {
            ways.remove(0)
        } else {
            vec![Part::Any(ways)]
        })
    };
    let block = |a: &Arg<'_>| -> Result<Vec<Part>, Refusal> {
        let lead = format!("{}{}{attribute}", t.param_open, a.key);
        if !a.fit.widens() {
            let value = value(&a.schema, raw, &a.path, a.fit)?;
            return Ok(valued(&lead, is_text(&a.schema), value));
        }
        let mut parts = vec![Part::Text(lead)];
        parts.extend(either(a)?);
        Ok(parts)
    };
    // A parameter the tool does not name: its name up to the quote that ends it,
    // and its value.
    let other = |u: Undeclared<'_>| -> Result<Vec<Part>, Refusal> {
        let any = |style| match style {
            Style::Raw(_) => Part::Free { max: None, style },
            _ => spaced_value(style),
        };
        let mut parts = vec![
            Part::Text(t.param_open.to_owned()),
            u.name(Ends {
                close: "\"",
                never: &["<"],
            }),
            Part::Text(attribute.to_owned()),
        ];
        parts.extend(if u.is_any() {
            vec![Part::Any(vec![
                valued("", true, vec![any(raw)]),
                valued("", false, vec![any(json)]),
            ])]
        } else {
            either(&u.value)?
        });
        Ok(parts)
    };
    let close = format!("{}\n", t.invoke_close);
    // The template's own empty line for a call of no parameters.
    let empty = "\n";
    let mut parts = vec![Part::Text("\">\n".to_owned())];
    if !f.fit.widens() && f.args.iter().all(|a| !a.required) {
        if f.args.is_empty() {
            parts.push(Part::Text(empty.to_owned()));
        } else {
            // Whichever parameters are written come in order.
            let optional: Vec<&Arg<'_>> = f.args.iter().collect();
            let none = vec![Part::Text(empty.to_owned())];
            parts.push(any_start(&optional, &block, "", none)?);
        }
        parts.push(Part::Text(close));
        return Ok(parts);
    }
    parts.extend(f.parameters(Order::Schema, empty, &close, &block, &other)?);
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::{ChatParser, Message, Tools};
    use crate::engine::{Decoder, Tokenizer};
    use crate::mock::MockTokenizer;
    use crate::museatem::ToolNames;
    use crate::reasoning::ReasoningFormat;

    /// Tekken's own text of Mistral 5's two call markers.
    const MISTRAL: [&str; 2] = ["[TOOL_CALLS]", "[ARGS]"];

    /// Muse's protocol tokens and their ids in its 202,048-token vocabulary,
    /// and Inkling 2's block tags and theirs: the recorded tables of
    /// `crates/tokenizer/tests` ([`the_mock_markers_are_the_recorded_ids`]).
    const MUSE: Marks = Marks(&[
        ("<|start|>", 200_022),
        ("<|message|>", 200_023),
        ("<|eom|>", 200_007),
        ("<|eot|>", 200_008),
    ]);
    const INKLING: Marks = Marks(&[
        ("<|message_model|>", 200_001),
        ("<|content_text|>", 200_004),
        ("<|content_thinking|>", 200_008),
        ("<|end_message|>", 200_010),
        ("<|content_invoke_tool_json|>", 200_049),
    ]);

    /// The mock's bytes, and these markers one special token each.
    struct Marks(&'static [(&'static str, u32)]);

    impl Tokenizer for Marks {
        fn encode(&self, text: &str) -> Vec<u32> {
            let mut ids = Vec::new();
            let mut rest = text;
            while let Some(c) = rest.chars().next() {
                let marker = self.0.iter().find(|(tag, _)| rest.starts_with(tag));
                let n = marker.map_or(c.len_utf8(), |(tag, _)| tag.len());
                match marker {
                    Some(&(_, id)) => ids.push(id),
                    None => ids.extend(MockTokenizer.encode(&rest[..n])),
                }
                rest = &rest[n..];
            }
            ids
        }
        fn guard<'a>(&self, text: &'a str, mark: &str) -> Cow<'a, str> {
            MockTokenizer.guard(text, mark)
        }
        fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
            MockTokenizer.encode_marked(text, mark)
        }
        fn decode(&self, ids: &[u32]) -> String {
            ids.iter()
                .map(|id| match self.0.iter().find(|(_, i)| i == id) {
                    Some((tag, _)) => (*tag).to_owned(),
                    None => MockTokenizer.decode(&[*id]),
                })
                .collect()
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
            200_050
        }
        fn is_special(&self, id: u32) -> bool {
            self.0.iter().any(|&(_, i)| i == id)
        }
    }

    /// Mistral 5's vocabulary: the fixture cut of its `tekken.json`, all of its
    /// special tokens in it.
    fn tekken() -> crate::vocab::Vocab {
        let gz: &[u8] = include_bytes!("../../tokenizer/tests/fixtures/mistral5/tekken.json.gz");
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(gz), &mut bytes)
            .expect("the fixture is gzip");
        let tok = tokenizer::Tekken::read(&bytes)
            .expect("the fixture reads")
            .tokenizer()
            .expect("the fixture loads");
        crate::vocab::Vocab::new(tok).expect("the vocabulary names its EOS")
    }

    /// The message the chat route's parser reads from the ids `ids`, one a push.
    fn read(tok: &dyn Tokenizer, prompt: &str, tools: Tools, ids: &[u32]) -> Message {
        let mut p = ChatParser::with_tools(prompt, ReasoningFormat::Deepseek, Some(tools))
            .reading_specials(tok)
            .streaming_calls();
        for &id in ids {
            let text = tok.decode(&[id]);
            let special = tok.is_special(id).then_some((0, text.len()));
            p.try_push(&text, special.as_slice()).expect("reads");
        }
        p.try_finish().expect("closes");
        p.message().clone()
    }

    /// A marker the vocabulary holds as one special token is markup only where
    /// that token wrote it: spelled by ordinary tokens it is text, in the
    /// answer, in the reasoning and inside a call's argument, and a reply that
    /// spells a whole call in ordinary tokens is content. Mistral 5's markers are
    /// read on its own vocabulary. Mutant: the markup's arm in
    /// `reading_specials` doing nothing reads the quoted marker as markup.
    #[test]
    fn a_marker_held_as_one_token_is_markup_only_where_that_token_wrote_it() {
        let tekken = tekken();
        let vocab = |text: &str| tekken.tokenizer().encode(text, false, false);
        let bytes = |text: &str| MockTokenizer.encode(text);
        for marker in MISTRAL {
            let ids = tekken.encode(marker);
            assert!(
                matches!(ids[..], [id] if tekken.is_special(id)),
                "{marker}: {ids:?}"
            );
            assert!(vocab(marker).len() > 1, "{marker} has an ordinary spelling");
        }
        // A reply's segments: `true` for a marker its special token writes.
        type Reply<'a> = &'a [(&'a str, bool)];
        let mistral: Reply<'_> = &[
            ("Write [TOOL_CALLS]f[ARGS]{} to call.", false),
            ("[TOOL_CALLS]", true),
            ("f", false),
            ("[ARGS]", true),
            (r#"{"v":"a [TOOL_CALLS] b"}"#, false),
        ];
        let muse: Reply<'_> = &[
            (" to=self", false),
            ("<|message|>", true),
            ("It ends <|eom|> here.", false),
            ("<|eom|>", true),
            ("<|start|>", true),
            ("assistant to=f", false),
            ("<|message|>", true),
            (
                "<atem:function_calls>\n<atem:invoke name=\"f\">\n\
                 <atem:parameter name=\"v\">a <|eom|> b</atem:parameter>\n\
                 </atem:invoke>\n</atem:function_calls>",
                false,
            ),
            ("<|eom|>", true),
            ("<|start|>", true),
            ("assistant to=user", false),
            ("<|message|>", true),
            ("Write <|start|>assistant to=self<|message|>x.", false),
            ("<|eot|>", true),
        ];
        let inkling: Reply<'_> = &[
            ("<|message_model|>", true),
            ("<|content_thinking|>", true),
            ("It ends <|end_message|> here.", false),
            ("<|end_message|>", true),
            ("<|message_model|>", true),
            ("<|content_text|>", true),
            (
                "Write <|message_model|>f<|content_invoke_tool_json|>.",
                false,
            ),
            ("<|end_message|>", true),
            ("<|message_model|>", true),
            ("f", false),
            ("<|content_invoke_tool_json|>", true),
            (r#"{"name":"f","args":{"v":"a <|end_message|> b"}}"#, false),
            ("<|end_message|>", true),
        ];
        type Case<'a> = (
            &'a dyn Tokenizer,
            &'a dyn Fn(&str) -> Vec<u32>,
            Tools,
            &'a str,
            Reply<'a>,
            [&'a str; 3],
        );
        let cases: [Case<'_>; 3] = [
            (
                &tekken,
                &vocab,
                Tools::Mistral,
                "",
                mistral,
                [
                    "",
                    "Write [TOOL_CALLS]f[ARGS]{} to call.",
                    r#"{"v":"a [TOOL_CALLS] b"}"#,
                ],
            ),
            (
                &MUSE,
                &bytes,
                Tools::MuseSpark(ToolNames::default()),
                "<|start|>assistant",
                muse,
                [
                    "It ends <|eom|> here.",
                    "Write <|start|>assistant to=self<|message|>x.",
                    r#"{"v":"a <|eom|> b"}"#,
                ],
            ),
            (
                &INKLING,
                &bytes,
                Tools::Inkling,
                "",
                inkling,
                [
                    "It ends <|end_message|> here.",
                    "Write <|message_model|>f<|content_invoke_tool_json|>.",
                    r#"{"v":"a <|end_message|> b"}"#,
                ],
            ),
        ];
        for (tok, ordinary, tools, prompt, reply, [reasoning, content, arguments]) in cases {
            let ids: Vec<u32> = reply
                .iter()
                .flat_map(|&(text, marker)| {
                    if marker {
                        tok.encode(text)
                    } else {
                        ordinary(text)
                    }
                })
                .collect();
            let m = read(tok, prompt, tools.clone(), &ids);
            let calls: Vec<(&str, &str)> = m
                .calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(
                (m.reasoning.as_str(), m.content.as_str(), calls),
                (reasoning, content, vec![("f", arguments)]),
                "{tools:?}"
            );
            let spelled: String = reply.iter().map(|&(text, _)| text).collect();
            let m = read(tok, prompt, tools.clone(), &ordinary(&spelled));
            assert_eq!(
                (m.reasoning.as_str(), m.content.as_str(), m.calls.len()),
                ("", spelled.as_str(), 0),
                "{tools:?}, in ordinary tokens"
            );
        }
    }

    /// DSML's tags hold one special token, `｜DSML｜`, and are markup only where it wrote them: a whole block in
    /// ordinary tokens is content, and inside an argument the tag that would end it is the argument's text,
    /// the noncharacters the scan marks with too. The streamed arguments are the call's. Both spellings, one
    /// token a push. Mutant: `read_specials` left out of the parser's arm reads the quoted block as a call.
    #[test]
    fn a_dsml_tag_is_markup_only_where_its_token_wrote_it() {
        use super::{DSML, JOINED_TAGS, SPACED_TAGS, STRING_TRUE, Spelling, WRITTEN, WRITTEN_END};
        const VOCAB: Marks = Marks(&[(DSML, 128_825)]);
        for (spelling, tags) in [
            (Spelling::Joined, &JOINED_TAGS),
            (Spelling::Spaced, &SPACED_TAGS),
        ] {
            let call = |value: &str| {
                format!(
                    "{}\n{}f\">\n{}v{STRING_TRUE}{value}{}\n{}\n{}",
                    tags.calls_open,
                    tags.invoke_open,
                    tags.param_open,
                    tags.param_close,
                    tags.invoke_close,
                    tags.calls_close
                )
            };
            let quoted = call("x");
            let forged = quoted.replace(DSML, WRITTEN);
            let value = format!("a {quoted}{forged} b");
            // A real token outside a tag is its text, and one a stop scan cuts is still its token.
            let mut p =
                ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(Tools::Dsml(spelling)))
                    .reading_specials(&VOCAB)
                    .streaming_calls();
            let real = call(&format!("a {DSML} b"));
            let text = format!("{DSML} is a token. {real}");
            let spans: Vec<(usize, usize)> = text
                .match_indices(DSML)
                .map(|(at, d)| (at, d.len()))
                .collect();
            let mut pieces = Vec::new();
            let mut from = 0;
            for to in spans
                .iter()
                .map(|&(at, _)| at + "｜DSML".len())
                .chain([text.len()])
            {
                let here: Vec<(usize, usize)> = spans
                    .iter()
                    .filter(|&&(at, _)| (from..to).contains(&at))
                    .map(|&(at, len)| (at - from, len))
                    .collect();
                p.try_push(&text[from..to], &here).expect("reads");
                pieces.extend(p.take_pieces());
                from = to;
            }
            p.try_finish().expect("closes");
            pieces.extend(p.take_pieces());
            assert_eq!(
                p.message().content,
                format!("{DSML} is a token. "),
                "{spelling:?}"
            );
            let sent: String = pieces
                .iter()
                .filter_map(|p| match p {
                    crate::callstream::CallPiece::Args { text, .. } => Some(text.as_str()),
                    crate::callstream::CallPiece::Open { .. } => None,
                })
                .collect();
            assert_eq!(sent, p.message().calls[0].arguments, "{spelling:?}");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&sent).expect("JSON"),
                serde_json::json!({ "v": format!("a {DSML} b") })
            );
            // The text around the value in the block the model means, its tokens the vocabulary's.
            let real = call("VALUE");
            let (head, tail) = real.split_once("VALUE").expect("the value's place");
            let mut p =
                ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(Tools::Dsml(spelling)))
                    .reading_specials(&VOCAB)
                    .streaming_calls();
            // A character a push, but for the token's own text.
            let mut feed = |text: &str, written: bool| {
                let mut rest = text;
                while let Some(c) = rest.chars().next() {
                    let token = written && rest.starts_with(DSML);
                    let n = if token { DSML.len() } else { c.len_utf8() };
                    let special = token.then_some((0, n));
                    p.try_push(&rest[..n], special.as_slice()).expect("reads");
                    rest = &rest[n..];
                }
            };
            feed(&format!("See {quoted}{forged}."), false);
            feed(head, true);
            feed(&value, false);
            feed(tail, true);
            p.try_finish().expect("closes");
            let m = p.message();
            let shown = |text: &str| text.replace(WRITTEN_END, "\u{FFFD}");
            assert_eq!(m.content, shown(&format!("See {quoted}{forged}.")));
            let calls: Vec<(&str, serde_json::Value)> = m
                .calls
                .iter()
                .map(|c| {
                    let arguments = serde_json::from_str(&c.arguments).expect("JSON");
                    (c.name.as_str(), arguments)
                })
                .collect();
            assert_eq!(
                calls,
                [("f", serde_json::json!({ "v": shown(&value) }))],
                "{spelling:?}"
            );
        }
    }

    /// A JSON value whose escapes spell the scan's own mark keeps them.
    #[test]
    fn a_json_escape_does_not_spell_the_scans_mark() {
        let raw = r#""\ufdd0DSML\ufdd0""#;
        assert_eq!(super::json_value(raw, false), raw);
    }

    /// The mock's markers have the ids the recorded tables give them: in every
    /// row a marker's id is there once for each time the text spells it, and
    /// never when special tokens are not parsed.
    #[test]
    fn the_mock_markers_are_the_recorded_ids() {
        for (marks, table) in [
            (MUSE, include_str!("../../tokenizer/tests/glimmer-ids.tsv")),
            (
                INKLING,
                include_str!("../../tokenizer/tests/inkling2-ids.tsv"),
            ),
        ] {
            for &(tag, id) in marks.0 {
                let mut spelled = 0;
                for row in table
                    .lines()
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                {
                    let columns: Vec<&str> = row.split('\t').collect();
                    let [hex, parsed, unparsed] = columns[..] else {
                        panic!("three columns: {row}");
                    };
                    let bytes: Vec<u8> = (0..hex.len())
                        .step_by(2)
                        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
                        .collect();
                    let id = id.to_string();
                    let count = |ids: &str| ids.split(' ').filter(|i| *i == id).count();
                    let n = String::from_utf8_lossy(&bytes).matches(tag).count();
                    assert_eq!((count(parsed), count(unparsed)), (n, 0), "{tag}: {hex}");
                    spelled += n;
                }
                assert!(spelled > 0, "{tag} is in no row");
            }
        }
    }

    /// With `reasoning_format: none` the content holds the think tags the model
    /// wrote, both of them, and not the one a prompt ended with. Whole and one
    /// character a push alike. Mutant: `emit` without its `split.opened` arm
    /// answers `why</think>Hi`.
    #[test]
    fn unsplit_reasoning_keeps_the_tags_the_model_wrote() {
        let unsplit = ReasoningFormat::None;
        let split = ReasoningFormat::Deepseek;
        for (prompt, format, text, reasoning, content) in [
            (
                "",
                unsplit,
                "<think>why</think>Hi",
                "",
                "<think>why</think>Hi",
            ),
            ("", unsplit, "<think>why", "", "<think>why"),
            ("", unsplit, "Hi", "", "Hi"),
            ("<think>", unsplit, "why</think>Hi", "", "why</think>Hi"),
            ("", split, "<think>why</think>Hi", "why", "Hi"),
        ] {
            let chars: Vec<String> = text.chars().map(String::from).collect();
            for pieces in [vec![text.to_owned()], chars] {
                let mut p = ChatParser::with_tools(prompt, format, Some(Tools::Hermes));
                for piece in &pieces {
                    p.try_push(piece, &[]).expect("no markup");
                }
                p.try_finish().expect("no markup");
                let m = p.message();
                assert_eq!(
                    (m.reasoning.as_str(), m.content.as_str()),
                    (reasoning, content),
                    "{prompt:?} {format:?} {text:?} in {} pieces",
                    pieces.len()
                );
            }
        }
    }
}
