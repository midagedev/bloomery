//! Key/value tool calls: the markup the GLM-5.3-Flash, Ling 3.3, Solar-Open2 and Hy4-flash
//! chat templates teach (their `tools` header and the assistant `tool_calls`
//! branch), parsed out of the text after the think span. All spell one
//! grammar, each under its own markers ([`KvSpelling`]):
//!
//! ```text
//! [GROUP_OPEN] (CALL_OPEN NAME (KEY_OPEN KEY KEY_CLOSE [VALUE_OPEN] VALUE VALUE_CLOSE)* CALL_CLOSE)+ [GROUP_CLOSE]
//!
//! GLM    <tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>…</tool_call>
//! Ling   <tool_call>NAME\n<arg_key>KEY</arg_key>\n<arg_value>VALUE</arg_value>\n…</tool_call>
//! Solar  <|tool_call:start|>NAME\n<|tool_arg:start|>KEY<|tool_arg:value|>VALUE<|tool_arg:end|>\n…<|tool_call:end|>
//! Hy4    <tool_calls:H><tool_call:H>NAME<arg_key:H>KEY</arg_key:H><arg_value:H>VALUE</arg_value:H>…</tool_call:H>…</tool_calls:H>
//! ```
//!
//! Ling's tags are GLM's, a line each: the line feed before a call (between two, and between the content
//! and the first) is the template's, not content. The source of a template does not tell the two apart; a
//! call it renders does ([`KvSpelling::shown_by`]).
//!
//! Hy4 spells every tag with its template's suffix (`H` is `:6124c78e` in Tencent's files and `:opensource`
//! in one converted from the Hy4.1-flash checkpoint: `gguf::arch::hy_v4_flash::TAGS`) and writes
//! all the calls of a message between one group's tags. The group's tags are markup, never content
//! (a spelling with none has no group): inside a group only whitespace stands between the calls,
//! any other text is a [`KvError::GroupText`], and a group the generation ends after its calls is
//! complete without its close (the calls closed already; a group that ends with no call is a
//! [`KvError::Unterminated`]). A call outside a group is a call all the same.
//!
//! Solar's key close is also what opens its value. The templates write a value
//! as JSON unless it is a string, which they write raw, so the text alone does
//! not say which a value is: the request's tool schema does, by the one rule
//! [`ArgTypes`] holds. Whitespace between tags is skipped (GLM-4.6's template
//! writes newlines there, as Ling's does, Solar's one after the name and after
//! each argument); a value is everything up to its close, a `<` included.
//!
//! A call is emitted when its close arrives; the arguments become a JSON
//! object in argument order, serialized to a string. Text before, between and
//! after calls is content, except the line feed a spelling writes before or
//! after a call. A call that does not follow the markup (no name, text where a tag
//! belongs, a value without its key, a key given twice, a value its schema
//! types as JSON that is not JSON) and a call still open when the stream ends
//! are a [`KvError`], never content and never dropped; the chat parser reads a
//! generation the token limit cut inside a call as an answer, not as this error
//! ([`crate::dsml::ChatParser::try_finish_at`]), unless an argument it completed
//! is already wrong (a key given twice, a value not JSON). The call a scan has
//! opened and not closed is reported as it is read ([`Scanned::open`]): its
//! name once a tag follows it, and the arguments so far, a prefix of the
//! arguments the call closes with, the text of a string argument as it arrives
//! and every other value once it is whole. The
//! chat parser's scan reads only the text each push adds
//! (`KvScan::push_stream`) and reports only the arguments it adds. Every
//! decision is independent of how the text and special-token offsets were cut into pieces.

use std::collections::HashMap;

use serde_json::Value;

use crate::callstream::{Args, Reading, find_from, held, read_value, string};
use crate::constrain::{
    Arg, Call, CallMode, Ends, Fun, Leaf, Order, Part, Refusal, Style, Takes, Undeclared, call,
    grouped, leaves, other_arguments, value,
};
use crate::dsml::{Scanned, ToolCall};
use crate::engine::Tokenizer;
use crate::qwenxml::{Begun, NULL, ParamUnread, READ_BEFORE, RawText, StringReads};
use crate::reasoning::{Marked, SpecialTags, partial_suffix};

/// How a template spells the key/value markup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSpelling {
    /// GLM's: `<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`.
    Glm,
    /// GLM's tags, a line each (Ling 3.3's, and GLM-4.6's): `<tool_call>NAME`, then
    /// `<arg_key>KEY</arg_key>` and `<arg_value>VALUE</arg_value>` per argument, then `</tool_call>`, each on
    /// a line of its own, and a line feed before a call that something stands before.
    GlmLines,
    /// Solar-Open's: `<|tool_call:start|>NAME` and a line feed, then
    /// `<|tool_arg:start|>KEY<|tool_arg:value|>VALUE<|tool_arg:end|>` and a line
    /// feed per argument, then `<|tool_call:end|>`.
    Solar,
    /// Hy4-flash's: every GLM tag with the template's suffix before its `>`, all the calls of a message
    /// between `<tool_calls:H>` and `</tool_calls:H>`.
    Hy4,
    /// The Hy4.1-flash checkpoint's: Hy4-flash's markup under the suffix `:opensource`.
    Hy41,
}

/// Which side of a call the line feed the template writes with it stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallLine {
    /// None: the calls stand back to back.
    None,
    /// Before a call that text or another call stands before.
    Before,
    /// After every call.
    After,
}

/// The markers of the Hy4 markup under one template's suffix: every tag is `<NAME`, the suffix and
/// `>`, or `</NAME` and them.
macro_rules! hy_markers {
    ($suffix:literal) => {
        Markers {
            group_open: concat!("<tool_calls", $suffix, ">"),
            group_close: concat!("</tool_calls", $suffix, ">"),
            call_open: concat!("<tool_call", $suffix, ">"),
            call_close: concat!("</tool_call", $suffix, ">"),
            key_open: concat!("<arg_key", $suffix, ">"),
            key_close: concat!("</arg_key", $suffix, ">"),
            value_open: concat!("<arg_value", $suffix, ">"),
            value_close: concat!("</arg_value", $suffix, ">"),
            newline: false,
            value_line: false,
            call_line: CallLine::None,
            not_in_key: &[
                concat!("</tool_calls", $suffix, ">"),
                concat!("<tool_call", $suffix, ">"),
                concat!("</tool_call", $suffix, ">"),
                concat!("<arg_key", $suffix, ">"),
                concat!("<arg_value", $suffix, ">"),
                concat!("</arg_value", $suffix, ">"),
            ],
        }
    };
}

/// The markers of one [`KvSpelling`].
#[derive(Debug)]
struct Markers {
    /// Opens the group the calls of a message stand in; empty when they stand alone.
    group_open: &'static str,
    /// Closes the group; empty with `group_open`.
    group_close: &'static str,
    /// Opens a call.
    call_open: &'static str,
    /// Closes a call.
    call_close: &'static str,
    /// Opens an argument's name.
    key_open: &'static str,
    /// Closes an argument's name.
    key_close: &'static str,
    /// Opens an argument's value after the name's close; empty when the
    /// name's close opens it.
    value_open: &'static str,
    /// Closes an argument's value.
    value_close: &'static str,
    /// Whether the template writes a line feed after the name and after each
    /// argument.
    newline: bool,
    /// Whether the template writes a line feed between an argument's name and
    /// its value's opening.
    value_line: bool,
    /// The line feed the template writes beside a call.
    call_line: CallLine,
    /// The tags beside its close that an argument's name spells none of.
    not_in_key: &'static [&'static str],
}

static GLM: Markers = Markers {
    group_open: "",
    group_close: "",
    call_open: "<tool_call>",
    call_close: "</tool_call>",
    key_open: "<arg_key>",
    key_close: "</arg_key>",
    value_open: "<arg_value>",
    value_close: "</arg_value>",
    newline: false,
    value_line: false,
    call_line: CallLine::None,
    not_in_key: &[
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "<arg_value>",
        "</arg_value>",
    ],
};

static GLM_LINES: Markers = Markers {
    newline: true,
    value_line: true,
    call_line: CallLine::Before,
    ..GLM
};

static SOLAR: Markers = Markers {
    group_open: "",
    group_close: "",
    call_open: "<|tool_call:start|>",
    call_close: "<|tool_call:end|>",
    key_open: "<|tool_arg:start|>",
    key_close: "<|tool_arg:value|>",
    value_open: "",
    value_close: "<|tool_arg:end|>",
    newline: true,
    value_line: false,
    call_line: CallLine::After,
    not_in_key: &[
        "<|tool_call:start|>",
        "<|tool_call:end|>",
        "<|tool_arg:start|>",
        "<|tool_arg:end|>",
    ],
};

static HY4: Markers = hy_markers!(":6124c78e");

static HY41: Markers = hy_markers!(":opensource");

impl Markers {
    /// Whether the calls of a message stand in a group.
    fn grouped(&self) -> bool {
        !self.group_open.is_empty()
    }

    /// The markup's tags: a reply's scan and a prompt's guard
    /// ([`crate::dsml::ToolFormat::tags`]) take them from here.
    fn tags(&self) -> Vec<&'static str> {
        [
            self.group_open,
            self.group_close,
            self.call_open,
            self.call_close,
            self.key_open,
            self.key_close,
            self.value_open,
            self.value_close,
        ]
        .into_iter()
        .filter(|t| !t.is_empty())
        .collect()
    }

    /// The text a call generation starts with, the group's opening when there is a group.
    fn opener(&self) -> &'static str {
        if self.grouped() {
            self.group_open
        } else {
            self.call_open
        }
    }

    /// The line break the template writes where [`Markers::newline`] says.
    fn line(&self) -> &'static str {
        if self.newline { "\n" } else { "" }
    }

    /// What the template writes from an argument's name to its value.
    fn to_value(&self) -> String {
        let line = if self.value_line { "\n" } else { "" };
        format!("{}{line}{}", self.key_close, self.value_open)
    }

    /// The tags a template spells to open a call, an argument's name and its
    /// value.
    fn openers(&self) -> [&'static str; 3] {
        let value = if self.value_open.is_empty() {
            self.key_close
        } else {
            self.value_open
        };
        [self.call_open, self.key_open, value]
    }

    /// An argument's name and the text after its close, from `k`, the text
    /// after the name's opening; `None` when the close is missing or a tag
    /// opens before it.
    fn split_key<'a>(&self, k: &'a str) -> Option<(&'a str, &'a str)> {
        let (key, after) = k.split_once(self.key_close)?;
        (!key.contains('<')).then_some((key, after))
    }

    /// The text from an argument's value on, `after` being the text after its
    /// name's close; `None` when the value's opening is missing.
    fn value_start<'a>(&self, after: &'a str) -> Option<&'a str> {
        if self.value_open.is_empty() {
            Some(after)
        } else {
            after.trim_start().strip_prefix(self.value_open)
        }
    }
}

impl KvSpelling {
    /// In the order a source is typed by: a spelling whose tags another one shares stands after it.
    const ALL: [KvSpelling; 5] = [
        KvSpelling::Glm,
        KvSpelling::GlmLines,
        KvSpelling::Solar,
        KvSpelling::Hy4,
        KvSpelling::Hy41,
    ];

    /// The markup's tags ([`Markers::tags`]).
    pub(crate) fn tags(self) -> Vec<&'static str> {
        self.markers().tags()
    }

    fn markers(self) -> &'static Markers {
        match self {
            KvSpelling::Glm => &GLM,
            KvSpelling::GlmLines => &GLM_LINES,
            KvSpelling::Solar => &SOLAR,
            KvSpelling::Hy4 => &HY4,
            KvSpelling::Hy41 => &HY41,
        }
    }

    /// The spelling a template `source` writes: the one whose call, name and
    /// value openers it all spells; `None` when it spells none. Two spellings of the same tags read as
    /// the first ([`KvSpelling::shown_by`] tells them apart).
    #[must_use]
    pub fn of_template(source: &str) -> Option<KvSpelling> {
        KvSpelling::ALL
            .into_iter()
            .find(|s| s.markers().openers().iter().all(|tag| source.contains(tag)))
    }

    /// This spelling, or the one of the same tags whose lines `rendered` shows, a render of the template
    /// as [`KvSpelling::of_rendered`] takes it. A render that shows neither leaves the source's.
    #[must_use]
    pub fn shown_by(self, rendered: &str, name: &str, key: &str, value: &str) -> KvSpelling {
        KvSpelling::of_rendered(rendered, name, key, value)
            .filter(|s| s.markers().openers() == self.markers().openers())
            .unwrap_or(self)
    }

    /// The spelling a template writes for a call, read from `rendered`, a render of an assistant
    /// turn that calls `name` with the string argument `key` = `value`: the one whose whole call
    /// (its group around it when it has one) is in it. A template that builds its tags from a
    /// variable (Hy4's `'<tool_call{}>'.format(HYTK)`) shows its spelling only here.
    #[must_use]
    pub fn of_rendered(rendered: &str, name: &str, key: &str, value: &str) -> Option<KvSpelling> {
        KvSpelling::ALL.into_iter().find(|s| {
            let m = s.markers();
            let line = m.line();
            let call = format!(
                "{}{name}{line}{}{key}{}{value}{}{line}{}",
                m.call_open,
                m.key_open,
                m.to_value(),
                m.value_close,
                m.call_close
            );
            rendered.contains(&format!("{}{call}", m.group_open))
        })
    }
}

/// How much of the offending text an error quotes.
const QUOTE: usize = 40;

/// A generation whose tool-call markup does not parse. `index` counts calls
/// in the generation from 0.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvError {
    /// The stream ended inside a call.
    #[error("tool call {index} is not closed by {close} when the generation ends: {text:?}")]
    Unterminated {
        index: usize,
        close: &'static str,
        text: String,
    },
    /// A call's opening not followed by a function name.
    #[error("tool call {index} names no function before {found:?}")]
    NoName { index: usize, found: String },
    /// Something else where the markup has a tag.
    #[error("tool call {index} ({name}): expected {expected}, found {found:?}")]
    Unexpected {
        index: usize,
        name: String,
        expected: String,
        found: String,
    },
    /// Text between the calls of a group that is neither a call's opening nor the group's close.
    #[error("tool calls group: expected {expected} after call {index}, found {found:?}")]
    GroupText {
        index: usize,
        expected: String,
        found: String,
    },
    /// One argument name twice in a call.
    #[error("tool call {index} ({name}): argument {key} given twice")]
    DuplicateKey {
        index: usize,
        name: String,
        key: String,
    },
    /// A value whose schema type is not a string, and which is not JSON.
    #[error(
        "tool call {index} ({name}): argument {key} has schema type {ty}, and its value is not \
         JSON: {value:?}"
    )]
    NotJson {
        index: usize,
        name: String,
        key: String,
        ty: String,
        value: String,
    },
}

impl KvError {
    /// The text of the call the generation ended inside, when that is the whole fault: markup that
    /// read as the template's so far and was not closed.
    pub(crate) fn unclosed(&self) -> Option<String> {
        match self {
            KvError::Unterminated { text, .. } => Some(text.clone()),
            _ => None,
        }
    }
}

/// What a tool schema says of one argument, by [`ArgTypes`]'s rule.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    /// The schema admits a string: the value is the raw text ([`RawText`]).
    Text(RawText),
    /// A `type` without `"string"`: the value is JSON; the type as written.
    Json(String),
    /// Neither: JSON where the text parses as it, else the raw text.
    Untyped,
}

/// What each argument's text is, by function and argument name, from a
/// request's `tools`: the one rule of the markups that write a string argument
/// raw and every other value as JSON (the key/value spellings here, ERNIE
/// 5.5's XML, Muse Spark's ATEM). Whether a schema admits a string is read as
/// Qwen3-Coder's markup reads it ([`StringReads`]: `type`, `$ref`, `anyOf`,
/// `oneOf`, `allOf`, `enum`, `const` and the string keywords).
///
/// - A schema that admits a string: the value is the raw text, byte for byte,
///   `null` alone the JSON null where the schema admits one ([`RawText`]).
///   Quotes around the text are its own. A forced call writes such an argument
///   so ([`argument_parts`]).
/// - One whose `type` names other types only: the value must be JSON, and text
///   that is not is the markup's to refuse.
/// - Anything else (a schema that names no type, an argument or a function the
///   tools do not declare): the JSON the text parses as, else the raw text.
///
/// An argument its tool does not name is of the first kind where the tool's
/// `additionalProperties` admits a string, and else of the third. They say nothing
/// of one it names, whatever that one's own schema leaves out.
///
/// Only an argument of the first kind is known before its value is whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArgTypes {
    kinds: HashMap<String, HashMap<String, Kind>>,
    /// The functions whose arguments beside the named ones admit a string.
    others: HashMap<String, Kind>,
}

impl ArgTypes {
    /// Reads OpenAI `tools` (each `{"type": "function", "function": {...}}` or
    /// the function object itself, as the template accepts both). Anything else
    /// in the list is left out.
    ///
    /// # Panics
    ///
    /// When a schema does not say within the server's bounds whether its value
    /// is a string. A request's tools are read by [`ArgTypes::try_of_tools`],
    /// which refuses such a one by name.
    #[must_use]
    pub fn of_tools(tools: Option<&Value>) -> ArgTypes {
        ArgTypes::try_of_tools(tools).expect(READ_BEFORE)
    }

    /// [`ArgTypes::of_tools`] of a request's tools.
    pub(crate) fn try_of_tools(tools: Option<&Value>) -> Result<ArgTypes, ParamUnread> {
        let mut types = ArgTypes::default();
        let mut reads = StringReads::new();
        for (i, tool) in tools
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            let f = tool.get("function").unwrap_or(tool);
            if let Some(name) = f.get("name").and_then(Value::as_str) {
                types.declare(&mut reads, i, name, f)?;
            }
        }
        Ok(types)
    }

    /// Adds the arguments of `function`, the function object of the tool
    /// `tools[index]`, under the name `name` the markup calls it by, its schemas
    /// read on the budget of `reads`.
    pub(crate) fn declare(
        &mut self,
        reads: &mut StringReads,
        index: usize,
        name: &str,
        function: &Value,
    ) -> Result<(), ParamUnread> {
        let root = function.get("parameters").unwrap_or(&Value::Null);
        let props = root.get("properties").and_then(Value::as_object);
        let args = self.kinds.entry(name.to_owned()).or_default();
        for (key, schema) in props.into_iter().flatten() {
            let text = reads
                .text(schema, root)
                .map_err(|why| ParamUnread::of(index, name, key, why))?;
            args.insert(key.clone(), kind_of(schema, text));
        }
        if let Some(other) = other_arguments(root) {
            let text = reads
                .text(other, root)
                .map_err(|why| ParamUnread::of_others(index, name, why))?;
            if let Some(text) = text {
                self.others.insert(name.to_owned(), Kind::Text(text));
            }
        }
        Ok(())
    }

    /// Whether the tools declare a function `name`.
    pub(crate) fn declares(&self, name: &str) -> bool {
        self.kinds.contains_key(name)
    }

    fn kind(&self, name: &str, key: &str) -> Option<&Kind> {
        let args = self.kinds.get(name)?;
        args.get(key).or_else(|| self.others.get(name))
    }

    /// What `so_far`, the text of the argument `key` of `name` from its first
    /// byte on, is: a string may be released as it arrives. `close` is the tag
    /// that ends the value. `None` for a value read once it is whole.
    pub(crate) fn begun(&self, name: &str, key: &str, so_far: &str, close: &str) -> Option<Begun> {
        match self.kind(name, key)? {
            Kind::Text(text) => Some(text.begun(so_far, close)),
            Kind::Json(_) | Kind::Untyped => None,
        }
    }

    /// The value the argument `key` of `name` has when its text is `raw`, as
    /// JSON text; the schema's type as written, when that asks for JSON and
    /// `raw` is not.
    pub(crate) fn read(&self, name: &str, key: &str, raw: &str) -> Result<String, &str> {
        let json = || serde_json::from_str::<Value>(raw).map(|v| v.to_string());
        match self.kind(name, key) {
            Some(Kind::Text(text)) => Ok(text.json(raw)),
            Some(Kind::Json(ty)) => json().map_err(|_| ty.as_str()),
            Some(Kind::Untyped) | None => Ok(json().unwrap_or_else(|_| string(raw))),
        }
    }
}

/// The [`Kind`] of an argument whose schema is `schema`, `text` what its text
/// is when that admits a string ([`StringReads::text`]).
fn kind_of(schema: &Value, text: Option<RawText>) -> Kind {
    if let Some(text) = text {
        return Kind::Text(text);
    }
    match schema.get("type") {
        Some(Value::String(s)) => Kind::Json(s.clone()),
        Some(Value::Array(a)) => {
            let names: Vec<&str> = a.iter().filter_map(Value::as_str).collect();
            if names.len() == a.len() {
                Kind::Json(names.join("|"))
            } else {
                Kind::Untyped
            }
        }
        _ => Kind::Untyped,
    }
}

/// The value of the argument `a` between its tags, as the parts structured
/// output forces: the text [`RawText`] reads back as a value of the schema, for
/// every markup that writes a string raw. A union whose branches are strings
/// and null is written as one of them unquoted: the branch alone where its own
/// text can be `null` or the union admits none, else the branch or `null`. Any
/// other union with a string in it is refused by name ([`value`]), or, widened,
/// any text, which reads back as the string it is. A widened argument of
/// another type is JSON whatever is left of its schema, as it is read.
pub(crate) fn argument_parts(a: &Arg<'_>, ends: Ends) -> Result<Vec<Part>, Refusal> {
    if a.fit.widens() && matches!(a.takes, Takes::Boolean | Takes::Json) {
        return value(&a.schema, Style::JsonInMarkup(ends), &a.path, a.fit);
    }
    let mut all = Vec::new();
    leaves(&a.schema, a.path.clone(), a.fit, &mut all);
    let style = Style::Raw(ends);
    let (texts, others): (Vec<_>, Vec<_>) = all.into_iter().partition(Leaf::is_text);
    let nulls = others.iter().all(Leaf::is_null);
    match &texts[..] {
        [text] if nulls && (others.is_empty() || writes_null(text)) => text.parts(style, a.fit),
        [text] if nulls && !is_free(text) => Ok(vec![Part::Any(vec![
            text.parts(style, a.fit)?,
            vec![Part::Text(NULL.to_owned())],
        ])]),
        _ => value(&a.schema, style, &a.path, a.fit),
    }
}

/// The value of an argument the tool does not name, between the tags of a markup
/// that writes a string raw: any text, or a value of the schema the tool gives
/// such arguments.
pub(crate) fn undeclared_parts(u: &Undeclared<'_>, ends: Ends) -> Result<Vec<Part>, Refusal> {
    if u.is_any() {
        return Ok(vec![Part::Free {
            max: None,
            style: Style::Raw(ends),
        }]);
    }
    argument_parts(&u.value, ends)
}

/// Whether the text schema `s` is a free string's: no literals name its values.
fn is_free(s: &Leaf<'_>) -> bool {
    s.ty.is_some() || s.node.get("enum").is_none() && s.node.get("const").is_none()
}

/// Whether a text of the text schema `s` may be `null`.
fn writes_null(s: &Leaf<'_>) -> bool {
    let free = is_free(s);
    let s = s.node;
    if free {
        return s
            .get("maxLength")
            .and_then(Value::as_u64)
            .is_none_or(|most| most >= NULL.len() as u64);
    }
    let literals = s.get("enum").and_then(Value::as_array);
    s.get("const").and_then(Value::as_str) == Some(NULL)
        || literals.is_some_and(|e| e.iter().any(|v| v.as_str() == Some(NULL)))
}

/// Streaming scanner over the text after the think span.
#[derive(Clone, Debug)]
pub struct KvScan {
    markers: &'static Markers,
    types: ArgTypes,
    /// Inside a call (its opening consumed).
    inside: bool,
    /// Inside a group, between its calls (its opening consumed, its close not).
    grouped: bool,
    /// The calls the open group has closed.
    group_calls: usize,
    /// A call has just closed and the line feed its spelling writes after it
    /// ([`CallLine::After`]) has not been settled.
    line_due: bool,
    /// Text not yet decided.
    buf: Marked,
    specials: SpecialTags,
    calls: usize,
    /// The call open at the start of `buf`, as far as it is read.
    read: CallRead,
}

impl KvScan {
    /// A scanner for `spelling`'s markup that types arguments by `types`.
    #[must_use]
    pub fn new(spelling: KvSpelling, types: ArgTypes) -> Self {
        KvScan {
            markers: spelling.markers(),
            types,
            inside: false,
            grouped: false,
            group_calls: 0,
            line_due: false,
            buf: Marked::default(),
            specials: SpecialTags::default(),
            calls: 0,
            read: CallRead::default(),
        }
    }

    /// Feeds text; returns the content that may be sent and the calls that
    /// closed.
    pub fn push(&mut self, piece: &str) -> Result<Scanned, KvError> {
        Ok(self
            .push_stream(piece, &[])?
            .whole(&self.read.call, self.calls))
    }

    /// Reads the tags around a call only where their special tokens wrote them,
    /// for those `tok` holds as one special token.
    pub(crate) fn read_specials(&mut self, tok: &dyn Tokenizer) {
        self.specials = SpecialTags::of(tok, &self.markers.tags());
    }

    /// [`KvScan::push`] that reads only the text `piece` adds and reports the
    /// open call's new arguments as `advances` instead of its whole text;
    /// `specials` gives the byte offset and length of each special token's
    /// text in `piece`.
    pub(crate) fn push_stream(
        &mut self,
        piece: &str,
        specials: &[(usize, usize)],
    ) -> Result<Scanned, KvError> {
        let m = self.markers;
        self.buf.push(piece, specials);
        let mut out = Scanned::default();
        let advances = out.advances.insert(Vec::new());
        loop {
            if self.inside {
                let end = loop {
                    let Some(at) = find_from(&self.buf.text, &mut self.read.closing, m.call_close)
                    else {
                        break None;
                    };
                    if self.specials.at(&self.buf, at, m.call_close) {
                        break Some(at);
                    }
                    self.read.closing = at + m.call_close.len();
                };
                let Some(end) = end else {
                    self.read.advance(m, &self.buf.text, &self.types);
                    self.read.call.send(self.calls, advances);
                    return Ok(out);
                };
                let (name, arguments) =
                    parse_call(m, &self.buf.text[..end], self.calls, &self.types)?;
                let call = ToolCall {
                    index: self.calls,
                    name,
                    arguments,
                };
                std::mem::take(&mut self.read).call.close(&call, advances);
                out.calls.push(call);
                self.calls += 1;
                self.group_calls += 1;
                self.buf.take_front(end + m.call_close.len());
                self.inside = false;
                self.line_due = m.call_line == CallLine::After;
            } else if self.grouped {
                match self.between_calls()? {
                    Between::Wait => return Ok(out),
                    Between::Call => self.inside = true,
                    Between::Close => self.grouped = false,
                }
            } else if self.line_due && !self.settle_line() {
                return Ok(out);
            } else if let Some((at, opens_group)) = self.next_opener() {
                let line = self.line_before(at);
                self.buf.take_text_into(at - line, &mut out.content);
                self.buf.take_front(line);
                if opens_group {
                    self.buf.take_front(m.group_open.len());
                    self.grouped = true;
                    self.group_calls = 0;
                } else {
                    self.buf.take_front(m.call_open.len());
                    self.inside = true;
                }
            } else {
                let held_back = partial_suffix(&self.buf.text, m.call_open)
                    .max(partial_suffix(&self.buf.text, m.group_open));
                let upto = self.buf.text.len() - held_back;
                let upto = upto - self.line_before(upto);
                self.buf.take_text_into(upto, &mut out.content);
                return Ok(out);
            }
        }
    }

    /// The bytes of the line feed that ends the buffer's text before `at`, where the spelling writes one
    /// before a call: 1, or 0 where there is none. It is no content before a call, so the text is held at it
    /// until what follows says which it is.
    fn line_before(&self, at: usize) -> usize {
        let line =
            self.markers.call_line == CallLine::Before && self.buf.text[..at].ends_with('\n');
        usize::from(line)
    }

    /// The first opener in the buffer, outside a call: where it starts and whether it is the
    /// group's (a spelling with no group has only calls').
    fn next_opener(&self) -> Option<(usize, bool)> {
        let m = self.markers;
        let call = self.specials.find(&self.buf, m.call_open);
        let group = m
            .grouped()
            .then(|| self.specials.find(&self.buf, m.group_open))
            .flatten();
        match (group, call) {
            (Some(g), Some(c)) if g < c => Some((g, true)),
            (Some(g), None) => Some((g, true)),
            (_, Some(c)) => Some((c, false)),
            (None, None) => None,
        }
    }

    /// Reads what follows a call inside a group: the whitespace between the tags is dropped, then the
    /// next call's opening or the group's close is consumed; anything else is a [`KvError::GroupText`],
    /// raised once [`QUOTE`] characters of it are in; text that can still grow into one of the two
    /// tags waits.
    fn between_calls(&mut self) -> Result<Between, KvError> {
        let m = self.markers;
        let rest = self.buf.text.trim_start_matches(char::is_whitespace);
        let skipped = self.buf.text.len() - rest.len();
        self.buf.take_front(skipped);
        if self.buf.text.is_empty() {
            return Ok(Between::Wait);
        }
        for (tag, then) in [
            (m.call_open, Between::Call),
            (m.group_close, Between::Close),
        ] {
            if self.specials.at(&self.buf, 0, tag) {
                self.buf.take_front(tag.len());
                return Ok(then);
            }
        }
        // Text that is no tag waits until the error's quote is whole, so the error is the same
        // whatever the pieces were; the end of the stream settles a shorter one.
        let text = self.buf.text.as_str();
        if held(m.call_open, text) || held(m.group_close, text) || text.chars().count() < QUOTE {
            return Ok(Between::Wait);
        }
        Err(KvError::GroupText {
            index: self.calls,
            expected: format!("{} or {}", m.call_open, m.group_close),
            found: quote(text),
        })
    }

    /// Settles the line feed after a call: dropped when the text starts with
    /// it, content when it starts with anything else. `false` while nothing
    /// is buffered to tell.
    fn settle_line(&mut self) -> bool {
        match self.buf.text.chars().next() {
            None => return false,
            Some('\n') => {
                self.buf.take_front(1);
            }
            Some(_) => {}
        }
        self.line_due = false;
        true
    }

    /// Releases what is held at the end of the stream; a call still open is
    /// an error.
    pub fn finish(&mut self) -> Result<Scanned, KvError> {
        let rest = std::mem::take(&mut self.buf).text;
        if self.grouped && !self.inside {
            return self.finish_group(&rest);
        }
        if self.inside {
            // Complete arguments keep their errors when the call is cut.
            if let Err(e @ (KvError::NotJson { .. } | KvError::DuplicateKey { .. })) =
                parse_call(self.markers, &rest, self.calls, &self.types)
            {
                return Err(e);
            }
            return Err(KvError::Unterminated {
                index: self.calls,
                close: self.markers.call_close,
                text: format!("{}{rest}", self.markers.call_open),
            });
        }
        Ok(Scanned {
            content: rest,
            ..Scanned::default()
        })
    }

    /// The end of a stream inside a group, between its calls, `rest` being the text left. The group is
    /// complete without its close once a call closed in it; with no call, or with text that was
    /// becoming a tag, it is [`KvError::Unterminated`] (the limit's cut, as the chat parser reads
    /// it); any other text is a [`KvError::GroupText`].
    fn finish_group(&self, rest: &str) -> Result<Scanned, KvError> {
        let m = self.markers;
        let rest = rest.trim_start_matches(char::is_whitespace);
        let unterminated = |text: &str| KvError::Unterminated {
            index: self.calls,
            close: m.group_close,
            text: text.to_owned(),
        };
        if rest.is_empty() {
            return if self.group_calls > 0 {
                Ok(Scanned::default())
            } else {
                Err(unterminated(m.group_open))
            };
        }
        if held(m.call_open, rest) || held(m.group_close, rest) {
            return Err(unterminated(rest));
        }
        Err(KvError::GroupText {
            index: self.calls,
            expected: format!("{} or {}", m.call_open, m.group_close),
            found: quote(rest),
        })
    }
}

/// What a group's text holds after a call, up to the next tag.
enum Between {
    /// The text may still grow into a tag.
    Wait,
    /// The next call's opening, consumed.
    Call,
    /// The group's close, consumed.
    Close,
}

/// The first characters of `s`, for an error.
fn quote(s: &str) -> String {
    s.chars().take(QUOTE).collect()
}

/// One call's body, the text between a call's opening and its close: its
/// function name and its arguments as a JSON object's text.
fn parse_call(
    m: &Markers,
    body: &str,
    index: usize,
    types: &ArgTypes,
) -> Result<(String, String), KvError> {
    let name_end = body.find('<').unwrap_or(body.len());
    let name = body[..name_end].trim();
    if name.is_empty() {
        return Err(KvError::NoName {
            index,
            found: quote(body),
        });
    }
    let unexpected = |expected: &str, found: &str| KvError::Unexpected {
        index,
        name: name.to_owned(),
        expected: expected.to_owned(),
        found: quote(found),
    };
    let mut args: Vec<(String, String)> = Vec::new();
    let mut rest = &body[name_end..];
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let Some(k) = rest.strip_prefix(m.key_open) else {
            return Err(unexpected(
                &format!("{} or {}", m.key_open, m.call_close),
                rest,
            ));
        };
        let Some((key, after)) = m.split_key(k) else {
            return Err(unexpected(m.key_close, k));
        };
        let Some(v) = m.value_start(after) else {
            return Err(unexpected(m.value_open, after.trim_start()));
        };
        let Some(value_end) = v.find(m.value_close) else {
            return Err(unexpected(m.value_close, v));
        };
        if args.iter().any(|(a, _)| a == key) {
            return Err(KvError::DuplicateKey {
                index,
                name: name.to_owned(),
                key: key.to_owned(),
            });
        }
        let raw = &v[..value_end];
        let value = types.read(name, key, raw).map_err(|ty| KvError::NotJson {
            index,
            name: name.to_owned(),
            key: key.to_owned(),
            ty: ty.to_owned(),
            value: quote(raw),
        })?;
        args.push((key.to_owned(), value));
        rest = &v[value_end + m.value_close.len()..];
    }
    let fields: Vec<String> = args
        .iter()
        .map(|(k, v)| format!("{}:{v}", Value::String(k.clone())))
        .collect();
    Ok((name.to_owned(), format!("{{{}}}", fields.join(","))))
}

/// The call a scan has opened and not closed, read from where the last push
/// stopped, the arguments [`parse_call`] will close with as a prefix: each
/// complete argument, and the text of a string as it arrives
/// ([`ArgTypes::begun`]), up to the tail that could still become a tag that ends
/// it.
/// A fault stops the reading where it stands: [`parse_call`] names it when the
/// call closes.
#[derive(Clone, Debug, Default)]
struct CallRead {
    call: Reading,
    stage: Stage,
    /// Where the stage's text starts, in the text after the call's opening.
    at: usize,
    /// How far the tag that ends the stage has been searched for.
    searched: usize,
    /// How far the call's close has been searched for.
    closing: usize,
}

#[derive(Clone, Debug, Default)]
enum Stage {
    /// The function name, up to the first tag.
    #[default]
    Name,
    /// Between arguments.
    Next,
    /// An argument's name.
    Key,
    /// The opening of the argument `key`'s value.
    Open(String),
    /// The value of the argument `key`; `streams` once its text is written into
    /// the arguments as it arrives, the key and the opening quote before it.
    Value { key: String, streams: bool },
    /// The text stopped being the template's markup: the close decides.
    Stopped,
}

impl CallRead {
    /// Reads `s`, the call's text after its opening so far (its close not in
    /// it), on from where the last read stopped.
    fn advance(&mut self, m: &Markers, s: &str, types: &ArgTypes) {
        loop {
            let next = match &mut self.stage {
                Stage::Name => {
                    let Some(end) = find_from(s, &mut self.searched, "<") else {
                        return;
                    };
                    let name = s[..end].trim();
                    if name.is_empty() {
                        Stage::Stopped
                    } else {
                        self.call.name = Some(name.to_owned());
                        self.call.args.push('{');
                        self.at = end;
                        Stage::Next
                    }
                }
                Stage::Next => {
                    let tail = &s[self.at..];
                    let rest = tail.trim_start();
                    self.at += tail.len() - rest.len();
                    match rest.strip_prefix(m.key_open) {
                        Some(k) => {
                            self.at = s.len() - k.len();
                            self.searched = self.at;
                            Stage::Key
                        }
                        None if held(m.key_open, rest) => return,
                        None => Stage::Stopped,
                    }
                }
                Stage::Key => {
                    let from = self.searched;
                    match find_from(s, &mut self.searched, m.key_close) {
                        Some(end) if !s[self.at..end].contains('<') => {
                            let key = s[self.at..end].to_owned();
                            self.at = end + m.key_close.len();
                            Stage::Open(key)
                        }
                        None if !s[from..self.searched].contains('<') => return,
                        _ => Stage::Stopped,
                    }
                }
                Stage::Open(key) => {
                    let tail = &s[self.at..];
                    // A value opened by the name's close starts right after it.
                    let rest = if m.value_open.is_empty() {
                        tail
                    } else {
                        tail.trim_start()
                    };
                    self.at += tail.len() - rest.len();
                    match rest.strip_prefix(m.value_open) {
                        Some(v) => {
                            self.at = s.len() - v.len();
                            self.searched = self.at;
                            Stage::Value {
                                key: std::mem::take(key),
                                streams: false,
                            }
                        }
                        None if held(m.value_open, rest) => return,
                        None => Stage::Stopped,
                    }
                }
                Stage::Value { key, streams } => {
                    let name = self.call.name.as_deref().unwrap_or_default();
                    if !*streams {
                        match types.begun(name, key, &s[self.at..], m.value_close) {
                            Some(Begun::Unsettled) => return,
                            Some(Begun::Text) => {
                                Args::key(&mut self.call.args, key);
                                self.call.args.push('"');
                                *streams = true;
                            }
                            Some(Begun::Null) | None => {}
                        }
                    }
                    let args = streams.then_some(&mut self.call.args);
                    let Some(end) =
                        read_value(s, &mut self.searched, m.value_close, m.call_close, args)
                    else {
                        return;
                    };
                    let raw = &s[self.at..end];
                    self.at = end + m.value_close.len();
                    if *streams {
                        self.call.args.push('"');
                        Stage::Next
                    } else {
                        match types.read(name, key, raw) {
                            Ok(value) => {
                                Args::key(&mut self.call.args, key);
                                self.call.args.push_str(&value);
                                Stage::Next
                            }
                            Err(_) => Stage::Stopped,
                        }
                    }
                }
                Stage::Stopped => return,
            };
            self.stage = next;
        }
    }
}

/// The call `spelling` spells, as the parts structured output forces: the
/// inverse of [`KvScan`]. The name, then the parameters as the object rule
/// writes them: the required ones, in the schema's order, then the optional
/// ones, each of which may be left out; watched, in any order
/// ([`Fun::parameters`]).
pub(crate) fn call_parts(
    spelling: KvSpelling,
    funs: &[Fun<'_>],
    mode: CallMode,
) -> Result<Call, Refusal> {
    let m = spelling.markers();
    let block = |a: &Arg<'_>| -> Result<Vec<Part>, Refusal> {
        let mut parts = vec![Part::Text(format!(
            "{}{}{}",
            m.key_open,
            a.key,
            m.to_value()
        ))];
        // The scan cuts the call at its close before it reads a value.
        let ends = Ends {
            close: m.value_close,
            never: std::slice::from_ref(&m.call_close),
        };
        parts.extend(argument_parts(a, ends)?);
        parts.push(Part::Text(format!("{}{}", m.value_close, m.line())));
        Ok(parts)
    };
    // An argument the tool does not name: its name up to the tag that ends it,
    // and its value, which the scan reads as the JSON it parses as or as text.
    let other = |u: Undeclared<'_>| -> Result<Vec<Part>, Refusal> {
        let mut parts = vec![
            Part::Text(m.key_open.to_owned()),
            u.name(Ends {
                close: m.key_close,
                never: m.not_in_key,
            }),
            Part::Text(m.to_value()),
        ];
        parts.extend(undeclared_parts(
            &u,
            Ends {
                close: m.value_close,
                never: std::slice::from_ref(&m.call_close),
            },
        )?);
        parts.push(Part::Text(format!("{}{}", m.value_close, m.line())));
        Ok(parts)
    };
    let name = |name: &str| format!("{name}{}", m.line());
    let one = |f: &Fun<'_>| f.parameters(Order::Schema, "", m.call_close, &block, &other);
    if !m.grouped() {
        return Ok(Call::opened(
            m.call_open,
            mode,
            call(mode, funs, "", name, one)?,
        ));
    }
    // The call stands in its group: forced, one call and the group's close; watched, the group
    // holds one call after another, each held to its schema, until the model closes it (the
    // template writes a conversation's calls in one group).
    let close = Part::Text(m.group_close.to_owned());
    let body = match mode {
        CallMode::Forced => call(mode, funs, m.call_open, name, |f| {
            let mut parts = one(f)?;
            parts.push(close.clone());
            Ok(parts)
        })?,
        CallMode::Watched => grouped(funs, [m.call_open, m.call_open, m.group_close], name, one)?,
    };
    Ok(Call::opened(m.opener(), mode, body))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::callstream::CallPiece;
    use crate::dsml::{ChatParser, Tools};
    use crate::museatem::ToolNames;
    use crate::qwenxml::{Framing, ParamKinds, StringUnread};
    use crate::reasoning::ReasoningFormat;

    /// The tools of a request whose one function `f` takes `v` under `schema`,
    /// beside the definitions the tests' `$ref`s point at.
    fn tools(schema: &Value) -> Value {
        json!([{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object",
            "$defs": {
                "text": {"type": "string"},
                "maybe": {"anyOf": [{"$ref": "#/$defs/text"}, {"type": "null"}]},
                "loop": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/loop"}]},
                "count": {"type": "integer"},
            },
            "properties": {"v": schema}}}}])
    }

    /// A call of `f` whose argument `v` has the text `raw`, in every markup that
    /// writes a string argument raw, each with the scan a request with `tools`
    /// runs.
    fn calls(tools: &Value, raw: &str) -> Vec<(String, Tools, String)> {
        let types = || ArgTypes::of_tools(Some(tools));
        let mut out: Vec<(String, Tools, String)> = KvSpelling::ALL
            .into_iter()
            .map(|s| {
                let m = s.markers();
                let (line, to_value) = (m.line(), m.to_value());
                (
                    format!("{s:?}"),
                    Tools::KvMarkup(s, types()),
                    format!(
                        "{}{}f{line}{}v{to_value}{raw}{}{line}{}{}",
                        m.group_open,
                        m.call_open,
                        m.key_open,
                        m.value_close,
                        m.call_close,
                        m.group_close
                    ),
                )
            })
            .collect();
        out.push((
            "ErnieXml".to_owned(),
            Tools::ErnieXml(types()),
            format!(
                "<ernie:tool_call>\n<invoke name=\"f\"><parameter name=\"v\">{raw}</parameter>\
                 </invoke>\n</ernie:tool_call>"
            ),
        ));
        out.push((
            "MuseSpark".to_owned(),
            Tools::MuseSpark(ToolNames::of_tools(Some(tools))),
            format!(
                " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n\
                 <atem:parameter name=\"v\">{raw}</atem:parameter>\n</atem:invoke>\n\
                 </atem:function_calls><|eom|>"
            ),
        ));
        out
    }

    /// [`calls`] in Qwen3-Coder's markup, which asks for JSON where a schema
    /// admits no string.
    fn qwen_calls(tools: &Value, raw: &str) -> Vec<(String, Tools, String)> {
        [(Framing::Lines, "\n", "\n"), (Framing::Compact, "", "")]
            .into_iter()
            .map(|(framing, open, close)| {
                (
                    format!("Qwen {framing:?}"),
                    Tools::QwenXml(framing, ParamKinds::of_tools(Some(tools))),
                    format!(
                        "<tool_call>\n<function=f>\n<parameter=v>{open}{raw}{close}</parameter>\n\
                         </function>\n</tool_call>"
                    ),
                )
            })
            .collect()
    }

    /// The argument text `p` has given out since the last call.
    fn given(p: &mut ChatParser) -> String {
        p.take_pieces()
            .into_iter()
            .filter_map(|piece| match piece {
                CallPiece::Args { text, .. } => Some(text),
                CallPiece::Open { .. } => None,
            })
            .collect()
    }

    /// The arguments of the one call in `text`: as the whole reply gives them,
    /// and as the fragments a stream of one character a push adds up to.
    fn arguments(scan: &Tools, text: &str) -> (String, String) {
        let parser = || ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(scan.clone()));
        let mut whole = parser();
        whole.try_push(text, &[]).expect("the call reads");
        whole.try_finish().expect("the call is closed");
        let [call] = whole.message().calls.as_slice() else {
            panic!("{text}: {:?}", whole.message());
        };
        let mut stream = parser().streaming_calls();
        let mut sent = String::new();
        for c in text.chars() {
            stream.try_push(&c.to_string(), &[]).expect("streams");
            sent.push_str(&given(&mut stream));
        }
        stream.try_finish().expect("the stream is closed");
        sent.push_str(&given(&mut stream));
        (call.arguments.clone(), sent)
    }

    /// An argument's schema says whether its text is a string, in every markup
    /// that writes a string raw, streamed and whole: where it admits a string
    /// the text is kept byte for byte, whatever else it admits, and `null` alone
    /// is the null of a schema that admits one. So does the schema a tool gives the
    /// arguments it does not name. `None` is the raw text. Mutants: the arguments
    /// a tool does not name read as ones no schema describes, here and in Qwen's scan;
    /// `RawText::json` without its `NULL` arm reads `null` as text under a
    /// nullable string; `kind_of` giving no kind for a schema with an `anyOf`
    /// reads `12345` as a number under a union; `ToolNames::argument` reading by
    /// `ArgTypes::default()` turns Muse's string `{"a": 1}` into an object.
    #[test]
    fn an_arguments_schema_says_whether_its_text_is_a_string() {
        let texts = [
            "{\"a\": 1}",
            "[1, \"a\"]",
            "12345",
            "1.5",
            "true",
            "null",
            "nulls",
            "\"q\"",
            " word\n",
        ];
        let all_text = texts.map(|raw| (raw, None));
        let or_null = texts.map(|raw| (raw, (raw == "null").then_some("null")));
        type Row<'a> = (Value, bool, Vec<(&'a str, Option<&'a str>)>);
        let mut rows: Vec<Row<'_>> = Vec::new();
        for schema in [
            json!({"type": "string"}),
            json!({"type": ["string"]}),
            json!({"$ref": "#/$defs/text"}),
            json!({"$ref": "#/$defs/loop"}),
            json!({"enum": ["12345", "true"]}),
            json!({"const": "null"}),
            json!({"allOf": [{"type": "string"}, {"maxLength": 9}]}),
            json!({"format": "date"}),
            json!({"type": "string", "enum": ["a", null]}),
            json!({"type": ["string", "integer"]}),
            json!({"anyOf": [{"type": "integer"}, {"type": "string"}]}),
            json!({"anyOf": [{"type": "string"}, {"type": "array"}, {"type": "number"}]}),
        ] {
            rows.push((schema, true, all_text.to_vec()));
        }
        for schema in [
            json!({"type": ["string", "null"]}),
            json!({"type": ["string", "integer", "null"]}),
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            json!({"oneOf": [{"type": "null"}, {"enum": ["a", "b"]}]}),
            json!({"$ref": "#/$defs/maybe"}),
            json!({"enum": ["a", null]}),
        ] {
            rows.push((schema, true, or_null.to_vec()));
        }
        // A schema that names other types only, and one that names none.
        rows.push((json!({"type": "integer"}), false, vec![("3", Some("3"))]));
        rows.push((
            json!({"description": "any"}),
            false,
            vec![("12345", Some("12345")), ("word", None)],
        ));
        let mut wrong = Vec::new();
        for (schema, string, cases) in &rows {
            let named = tools(schema);
            let mut unnamed = named.clone();
            let parameters = &mut unnamed[0]["function"]["parameters"];
            parameters["properties"] = json!({});
            parameters["additionalProperties"] = schema.clone();
            for &(raw, json) in cases {
                let value = json.map_or_else(|| Value::from(raw).to_string(), str::to_owned);
                let want = format!("{{\"v\":{value}}}");
                let mut read = calls(&named, raw);
                read.extend(calls(&unnamed, raw));
                if *string {
                    read.extend(qwen_calls(&named, raw));
                    read.extend(qwen_calls(&unnamed, raw));
                }
                for (markup, scan, text) in read {
                    let (whole, streamed) = arguments(&scan, &text);
                    if whole != want || streamed != want {
                        wrong.push(format!(
                            "{markup} {schema} {raw:?}: whole {whole}, streamed {streamed}, \
                             want {want}"
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A declared argument is read by its own schema, one that names no `type` too:
    /// what the tool says of the arguments it does not name is no word on it.
    /// Mutant: a `declare` that keeps no kind for such a schema reads `20` as the
    /// string its tool takes elsewhere.
    #[test]
    fn a_declared_argument_is_not_read_as_an_undeclared_one() {
        let mut wrong = Vec::new();
        for schema in [
            json!({"anyOf": [{"type": "integer"}, {"type": "number"}]}),
            json!({"enum": [1, 20]}),
            json!({"const": 20}),
            json!({"$ref": "#/$defs/count"}),
            json!({}),
        ] {
            let mut tools = tools(&schema);
            tools[0]["function"]["parameters"]["additionalProperties"] = json!({"type": "string"});
            for (markup, scan, text) in calls(&tools, "20") {
                let read = arguments(&scan, &text);
                if read != ("{\"v\":20}".to_owned(), "{\"v\":20}".to_owned()) {
                    wrong.push(format!("{markup} {schema}: {read:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The text of a string that may be null goes out from the push that makes
    /// it no start of `null` and its close; until then nothing of the argument
    /// does. Muse Spark's scan gives each parameter whole, so it is left out.
    /// Mutant: `RawText::begun` holding every text of `OrNull` until its close
    /// gives nothing at `w`.
    #[test]
    fn a_string_that_may_be_null_streams_once_it_is_not() {
        type Case<'a> = (&'a [(&'a str, &'a str)], &'a str);
        let cases: [Case<'_>; 6] = [
            (
                &[("w", "{\"v\":\"w"), ("ord", "{\"v\":\"word")],
                "{\"v\":\"word\"}",
            ),
            (&[("nul", "{"), ("l", "{")], "{\"v\":null}"),
            (
                &[("null", "{"), ("able", "{\"v\":\"nullable")],
                "{\"v\":\"nullable\"}",
            ),
            (&[("nu", "{"), ("t", "{\"v\":\"nut")], "{\"v\":\"nut\"}"),
            (&[("nu", "{")], "{\"v\":\"nu\"}"),
            (&[("", "{")], "{\"v\":\"\"}"),
        ];
        let tools = tools(&json!({"type": ["string", "null"]}));
        let mut read = calls(&tools, "\u{1}");
        read.extend(qwen_calls(&tools, "\u{1}"));
        read.retain(|(markup, ..)| markup != "MuseSpark");
        for (markup, scan, text) in read {
            let (head, tail) = text.split_once('\u{1}').expect("the value's place");
            for (pushes, whole) in cases {
                let mut p =
                    ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(scan.clone()))
                        .streaming_calls();
                p.try_push(head, &[]).expect("streams");
                let mut sent = given(&mut p);
                for &(push, so_far) in pushes {
                    p.try_push(push, &[]).expect("streams");
                    sent.push_str(&given(&mut p));
                    assert_eq!(sent, so_far, "{markup} {whole}: after {push:?}");
                }
                p.try_push(tail, &[]).expect("streams");
                p.try_finish().expect("closes");
                sent.push_str(&given(&mut p));
                assert_eq!(sent, whole, "{markup}");
            }
        }
    }

    /// What a string argument's text is, by its schema: `null` is the JSON null
    /// where every keyword that names the value's types admits one. Mutants, in
    /// `StringReads::null`: without the `enum` arm the row of the `enum` beside a
    /// nullable `type` admits one; without the string-keyword arm `format` alone
    /// does; a branch met again that counts as one that admits a null makes the
    /// loop nullable.
    #[test]
    fn a_string_schema_says_whether_null_is_its_null() {
        let root = json!({"$defs": {"s": {"type": "string"},
            "loop": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/loop"}]}}});
        let (always, or_null) = (Some(RawText::Always), Some(RawText::OrNull));
        for (schema, text) in [
            (json!({"type": "string"}), always),
            (json!({"type": ["null", "string"]}), or_null),
            (json!({"type": ["null", "string"], "maxLength": 9}), or_null),
            (
                json!({"type": ["null", "string"], "enum": ["a", "b"]}),
                always,
            ),
            (
                json!({"type": ["null", "string"], "enum": ["a", null]}),
                or_null,
            ),
            (json!({"type": ["null", "string"], "const": "a"}), always),
            (json!({"$ref": "#/$defs/s"}), always),
            (json!({"$ref": "#/$defs/loop"}), always),
            (json!({"format": "uuid"}), always),
            (json!({"pattern": "^a"}), always),
            (json!({"const": "a"}), always),
            (json!({"enum": ["a", 1, 1.5]}), always),
            (
                json!({"anyOf": [{"$ref": "#/$defs/s"}, {"type": "null"}]}),
                or_null,
            ),
            (json!({"oneOf": [{"type": "string"}, {}]}), or_null),
            (
                json!({"allOf": [{"type": ["string", "null"]}, {"$ref": "#/$defs/s"}]}),
                always,
            ),
            (
                json!({"allOf": [{"type": ["string", "null"]}, {"type": ["null", "string"]}]}),
                or_null,
            ),
            (json!({"type": "integer"}), None),
            (json!({"type": ["integer", "null"]}), None),
            (json!({}), None),
        ] {
            assert_eq!(
                StringReads::new().text(&schema, &root),
                Ok(text),
                "{schema}"
            );
        }
    }

    /// A tool whose parameter `v` is `schema`, over a chain of `links`
    /// definitions, each a `$ref` to the next and the last a string.
    fn chained(schema: &Value, links: usize) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 1..links {
            defs.insert(
                format!("d{}", i - 1),
                json!({"$ref": format!("#/$defs/d{i}")}),
            );
        }
        defs.insert(format!("d{}", links - 1), json!({"type": "string"}));
        json!([{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "$defs": defs, "properties": {"v": schema}}}}])
    }

    /// Why each markup's types cannot be read from `tools`, with the path named.
    fn unread(tools: &Value) -> [Option<ParamUnread>; 3] {
        [
            ArgTypes::try_of_tools(Some(tools)).err(),
            ParamKinds::try_of_tools(Some(tools)).err(),
            ToolNames::try_of_tools(Some(tools)).err(),
        ]
    }

    /// A schema is read down 128 levels and a request's tools for 4,194,304
    /// steps, the read of the null beside a string on the same bounds; past one
    /// the parameter is refused by name. Mutants: `StringReads::null` without
    /// its depth check reads the second chain; `ArgTypes::try_of_tools` with a
    /// `StringReads` per tool reads the wide tools.
    #[test]
    fn a_schema_past_the_bounds_of_the_read_is_refused_by_name() {
        let chain = json!({"$ref": "#/$defs/d0"});
        let beside = json!({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/d0"}]});
        let at = "tools[0].f.parameters.properties.v";
        for (schema, links) in [(&chain, 128), (&beside, 127)] {
            assert_eq!(unread(&chained(schema, links)), [None, None, None]);
            for e in unread(&chained(schema, links + 1)) {
                let e = e.expect("one level too many");
                assert_eq!((e.at.as_str(), e.why), (at, StringUnread::Deep));
                assert!(e.to_string().starts_with(&format!("{at}: ")), "{e}");
            }
        }
        // 65 tools that each scan one list of 65,536 numbers.
        let numbers: Vec<u32> = (0..1 << 16).collect();
        let wide: Vec<Value> = (0..65)
            .map(|i| {
                json!({"type": "function", "function": {"name": format!("f{i}"), "parameters": {
                    "type": "object", "properties": {"v": {"enum": numbers}}}}})
            })
            .collect();
        for e in unread(&Value::Array(wide)) {
            let e = e.expect("too many steps");
            assert_eq!(e.why, StringUnread::Long);
            assert_eq!(e.at, "tools[63].f63.parameters.properties.v");
        }
    }
}
