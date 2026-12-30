//! Qwen3-Coder tool calls: the XML markup the Qwen3.6 and Qwen3.8 chat
//! templates teach (their `tools` header and the assistant `tool_calls`
//! branch), parsed out of the text after the think span.
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! A value is the text between `<parameter=KEY>\n` and `\n</parameter>\n`,
//! byte for byte: a source file that starts indented or ends in a newline
//! keeps it. That is the [`Framing::Lines`] spelling, Qwen3.6's and Qwen3.8's;
//! a template that renders a call compactly (MiMo's,
//! `<parameter=KEY>VALUE</parameter>`) is [`Framing::Compact`]: the value is the
//! bytes between the two tags, a newline in it its own. What the value is read
//! as the request's tool schema says: a parameter whose schema can resolve to a
//! string ([`StringReads`]) is the raw text, `null` alone the JSON null where
//! the schema admits one ([`RawText`]); a `boolean` parameter, as
//! Qwen3-Coder's reference parser reads one, is `true` or `false` in either
//! case ([`boolean`]), spelled in lower case; every other parameter (another
//! `type`, a `type` list without `string`, or no `type` at all) is JSON,
//! spelled in `arguments` as the model wrote it, a control character inside
//! one of its strings escaped ([`json_value`]).
//!
//! A call is emitted when its `</tool_call>` arrives; the parameters become a
//! JSON object in the model's order, serialized compactly to a string. Text
//! before the first call, and after the calls once something other than the
//! layout follows, is content; the whitespace a closed call's layout left is
//! nothing, as the template writes its calls one newline apart. Under a
//! template that teaches no think span ([`Framing::Coder`], Qwen3-Coder's
//! own) the first call may also open bare, `<function=NAME>` with no
//! `<tool_call>` before it — the omission the model now and then makes, as
//! llama.cpp's `tool_call_first` reads it: the name must name one of the
//! request's tools, the call still closes with `</tool_call>`, and a second
//! call needs its own `<tool_call>`. Markup that
//! does not parse — no function opener, no name, text where a tag belongs, a
//! function or a parameter the request's tools do not name, one parameter
//! twice, a value its schema types JSON that is not JSON, a boolean that is
//! neither word — and a call still open when the stream ends are a
//! [`QwenXmlError`], never content and never dropped; the chat parser reads a
//! generation the token limit cut inside a call as an answer, not as this error
//! ([`crate::dsml::ChatParser::try_finish_at`]).
//! The call a scan has opened and not closed is reported as it is read
//! ([`Scanned::open`]): its name once `<function=NAME>` is whole, and the
//! arguments so far, a prefix of the arguments the call closes with, the text
//! of a string parameter as it arrives. Every decision is independent of how
//! the text and special-token offsets were cut into pieces. A `<tool_call>` or `</tool_call>`
//! the vocabulary holds as one special token is markup only where that token
//! wrote it ([`SpecialTags`]): spelled in ordinary tokens it is text, content
//! outside a call and no close inside one.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::callstream::{self, Reading, held, read_value};
use crate::constrain::{
    Arg, Call, CallMode, DEPTH_MAX, Ends, Fit, Fun, Order, Part, READ_STEPS_MAX, Refusal, Style,
    Takes, Undeclared, call, other_arguments, value,
};
use crate::dsml::{Scanned, ToolCall};
use crate::engine::Tokenizer;
use crate::glmxml::{argument_parts, undeclared_parts};
use crate::reasoning::{Marked, SpecialTags, partial_suffix};

// The format's markup is its description's (the models crate's `function_xml`, not this crate's `models` module),
// the strings the template table names a file's format by.
use ::models::function_xml::PARAM_VALUE_CLOSE;
pub use ::models::function_xml::{
    CALL_CLOSE, CALL_OPEN, FUNCTION_CLOSE, FUNCTION_OPEN, PARAM_CLOSE, PARAM_OPEN,
};

/// How a template frames a parameter's value, a fact of the template that its
/// rendered call shows ([`Framing::of_rendered`]): one parser reads both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    /// `<parameter=KEY>\nVALUE\n</parameter>`: the newline after the opener and
    /// the one before the closer (with the one after it) are the markup's own.
    Lines,
    /// The lines framing of a template that renders no think span
    /// (Qwen3-Coder's own): its model has no span to reason in, and its first
    /// call may open bare, `<function=NAME>` with no `<tool_call>` before it
    /// (llama.cpp's `tool_call_first`).
    Coder,
    /// `<parameter=KEY>VALUE</parameter>`: the value is the bytes between the
    /// tags, whatever whitespace they hold.
    Compact,
}

impl Framing {
    /// What follows `<parameter=KEY>` before the value's first byte.
    const fn value_open(self) -> &'static str {
        match self {
            Framing::Lines | Framing::Coder => "\n",
            Framing::Compact => "",
        }
    }

    /// The text that ends a value, and is consumed with it.
    const fn value_close(self) -> &'static str {
        match self {
            Framing::Lines | Framing::Coder => PARAM_VALUE_CLOSE,
            Framing::Compact => PARAM_CLOSE,
        }
    }

    /// The framing a rendered assistant call shows: the text a template wrote
    /// for `<parameter=key>` holding the string `value` in its last
    /// `<tool_call>` (the probe's call; a header's example sits before it),
    /// read with the scanner's own delimiters, so the framing found is one
    /// the scanner closes. `None` when that call renders no such parameter,
    /// or in a spelling that is neither.
    pub(crate) fn of_rendered(rendered: &str, key: &str, value: &str) -> Option<Framing> {
        let (_, call) = rendered.rsplit_once(CALL_OPEN)?;
        let (_, after) = call.split_once(&format!("{PARAM_OPEN}{key}>"))?;
        [Framing::Lines, Framing::Compact]
            .into_iter()
            .find(|framing| {
                after.starts_with(&format!(
                    "{}{value}{}",
                    framing.value_open(),
                    framing.value_close()
                ))
            })
    }
}

/// How much of the offending text an error quotes.
const QUOTE: usize = 40;

/// The markup's tags: a reply's scan and a prompt's guard
/// ([`crate::dsml::ToolFormat::tags`]) take them from here.
pub(crate) const TAGS: &[&str] = &[
    CALL_OPEN,
    CALL_CLOSE,
    FUNCTION_OPEN,
    FUNCTION_CLOSE,
    PARAM_OPEN,
    PARAM_CLOSE,
];

/// A generation whose tool-call markup does not parse. `index` counts calls
/// in the generation from 0.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QwenXmlError {
    /// The stream ended inside a call.
    #[error("tool call {index} is not closed by {CALL_CLOSE} when the generation ends: {text:?}")]
    Unterminated { index: usize, text: String },
    /// `<tool_call>` not followed by `<function=NAME>`.
    #[error("tool call {index} opens no function: {found:?}")]
    NoFunction { index: usize, found: String },
    /// `<function=` with no name before its `>`.
    #[error("tool call {index} names no function before {found:?}")]
    NoName { index: usize, found: String },
    /// Something else where the markup has a tag.
    #[error("tool call {index} ({name}): expected {expected}, found {found:?}")]
    Unexpected {
        index: usize,
        name: String,
        expected: &'static str,
        found: String,
    },
    /// A function the request's tools do not name.
    #[error("tool call {index}: the request's tools name no function {name}")]
    UnknownFunction { index: usize, name: String },
    /// A parameter the request's tools do not name.
    #[error("tool call {index} ({name}): the request's tools name no parameter {key}")]
    UnknownParameter {
        index: usize,
        name: String,
        key: String,
    },
    /// One parameter twice in a call.
    #[error("tool call {index} ({name}): parameter {key} given twice")]
    DuplicateParameter {
        index: usize,
        name: String,
        key: String,
    },
    /// A value that is not JSON where the schema typed it JSON.
    #[error(
        "tool call {index} ({name}): parameter {key} is typed {ty}, and its value is not JSON: {value:?}"
    )]
    NotJson {
        index: usize,
        name: String,
        key: String,
        /// The schema's own spelling of the type, `none` when it wrote none.
        ty: String,
        value: String,
    },
    /// A value that is neither `true` nor `false` where the schema typed it boolean.
    #[error(
        "tool call {index} ({name}): parameter {key} is typed boolean, and its value is neither true nor false: {value:?}"
    )]
    NotBoolean {
        index: usize,
        name: String,
        key: String,
        value: String,
    },
}

impl QwenXmlError {
    /// The text of the call the generation ended inside, when that is the whole fault: markup that
    /// read as the template's so far and was not closed.
    pub(crate) fn unclosed(&self) -> Option<String> {
        match self {
            QwenXmlError::Unterminated { text, .. } => Some(text.clone()),
            _ => None,
        }
    }
}

/// What a parameter's schema says of its value.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    /// The schema admits a string: the value is the raw text ([`RawText`]).
    Text(RawText),
    /// `type: boolean`: `true` or `false` in either case ([`boolean`]).
    Bool,
    /// Every other schema: the value must be JSON. The type as written, for
    /// the error.
    Json(String),
    /// A parameter the function takes and does not name, whose schema, if it gives
    /// one, admits no string: JSON where the text parses as it, else text
    /// ([`undeclared`]).
    Undeclared,
}

/// Parameter kinds by function and parameter name, from a request's `tools`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParamKinds {
    kinds: HashMap<String, HashMap<String, Kind>>,
    /// The functions whose schema admits a parameter it does not name, and that
    /// one's kind: a text where its schema ([`other_arguments`]) admits a string,
    /// as a named one's is.
    open: HashMap<String, Kind>,
}

impl ParamKinds {
    /// Reads OpenAI `tools` (each `{"type": "function", "function": {...}}` or
    /// the function object itself, as the template accepts both): every
    /// `parameters.properties.<key>`'s schema as a [`Kind`]. A function the
    /// tools do not name is left out, and a call that writes it meets
    /// [`QwenXmlError::UnknownFunction`]; a parameter its function does not name
    /// is JSON where its text parses as it and else text, and text alone where the
    /// function's `additionalProperties` admits a string, unless the function's
    /// schema says it takes none: then it is a
    /// [`QwenXmlError::UnknownParameter`].
    ///
    /// # Panics
    ///
    /// When a schema does not say within the server's bounds whether its value
    /// is a string. A request's tools are read by
    /// [`ParamKinds::try_of_tools`], which refuses such a one by name.
    #[must_use]
    pub fn of_tools(tools: Option<&Value>) -> ParamKinds {
        ParamKinds::try_of_tools(tools).expect(READ_BEFORE)
    }

    /// [`ParamKinds::of_tools`] of a request's tools.
    pub(crate) fn try_of_tools(tools: Option<&Value>) -> Result<ParamKinds, ParamUnread> {
        let mut kinds: HashMap<String, HashMap<String, Kind>> = HashMap::new();
        let mut open = HashMap::new();
        let mut reads = StringReads::new();
        for (i, tool) in tools
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            let f = tool.get("function").unwrap_or(tool);
            let Some(name) = f.get("name").and_then(Value::as_str) else {
                continue;
            };
            let root = f.get("parameters").unwrap_or(&Value::Null);
            let props = root.get("properties").and_then(Value::as_object);
            if let Some(other) = other_arguments(root) {
                let text = reads
                    .text(other, root)
                    .map_err(|why| ParamUnread::of_others(i, name, why))?;
                open.insert(name.to_owned(), text.map_or(Kind::Undeclared, Kind::Text));
            }
            let args = kinds.entry(name.to_owned()).or_default();
            for (key, schema) in props.into_iter().flatten() {
                let text = reads
                    .text(schema, root)
                    .map_err(|why| ParamUnread::of(i, name, key, why))?;
                args.insert(key.clone(), kind_of(schema, text));
            }
        }
        Ok(ParamKinds { kinds, open })
    }

    fn names(&self, name: &str) -> bool {
        self.kinds.contains_key(name)
    }

    /// Whether a tool's name starts with `part`: a name still arriving may
    /// yet be one the tools hold.
    fn may_name(&self, part: &str) -> bool {
        self.kinds.keys().any(|name| name.starts_with(part))
    }

    fn kind(&self, name: &str, key: &str) -> Option<&Kind> {
        let args = self.kinds.get(name)?;
        args.get(key).or_else(|| self.open.get(name))
    }
}

/// A parameter whose schema does not say within the bounds of [`StringReads`]
/// whether its value is a string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum StringUnread {
    #[error(
        "whether it is a string lies more than {DEPTH_MAX} levels of $ref, anyOf, oneOf and allOf \
         down its schema, the most this server reads"
    )]
    Deep,
    #[error(
        "the request's tools take more than {READ_STEPS_MAX} steps to read which of their \
         parameters are strings, the most this server takes"
    )]
    Long,
}

/// The reads of one request's tools that say which parameters are strings,
/// held to one budget of [`READ_STEPS_MAX`] steps together and to [`DEPTH_MAX`]
/// levels each.
pub(crate) struct StringReads {
    left: usize,
}

impl StringReads {
    pub(crate) fn new() -> StringReads {
        StringReads {
            left: READ_STEPS_MAX,
        }
    }

    /// Whether a parameter's `schema` lets its value be a string, read the way
    /// llama.cpp's `common_schema_info::resolves_to_string` reads it: a `type`
    /// that names `string` (alone or in a list), an `anyOf` or `oneOf` branch
    /// that does, an `allOf` whose components all do, a string `const` or
    /// `enum` member, a string keyword (`pattern`, `minLength`, `maxLength`) or
    /// a string `format`. A `$ref` into the tool's `parameters`, `root` (`#/…`),
    /// is followed, each once per parameter; any other `$ref`, or one met
    /// again, is not a string.
    pub(crate) fn is_string(&mut self, schema: &Value, root: &Value) -> Result<bool, StringUnread> {
        self.node(schema, root, &mut HashSet::new(), 0)
    }

    fn charge(&mut self, steps: usize) -> Result<(), StringUnread> {
        self.left = self.left.checked_sub(steps).ok_or(StringUnread::Long)?;
        Ok(())
    }

    /// Whether `found` is an entry of `list`, each entry scanned charged.
    fn lists(
        &mut self,
        list: Option<&Value>,
        found: impl Fn(&Value) -> bool,
    ) -> Result<bool, StringUnread> {
        let list: &[Value] = list.and_then(Value::as_array).map_or(&[], Vec::as_slice);
        let at = list.iter().position(found);
        self.charge(at.map_or(list.len(), |at| at + 1))?;
        Ok(at.is_some())
    }

    /// [`StringReads::is_string`] of a schema `depth` levels down, `seen` the
    /// `$ref`s this parameter has followed.
    fn node<'v>(
        &mut self,
        schema: &'v Value,
        root: &'v Value,
        seen: &mut HashSet<&'v str>,
        depth: usize,
    ) -> Result<bool, StringUnread> {
        if depth > DEPTH_MAX {
            return Err(StringUnread::Deep);
        }
        self.charge(1)?;
        let Some(s) = schema.as_object() else {
            return Ok(false);
        };
        if let Some(r) = s.get("$ref") {
            let Some(r) = r.as_str() else {
                return Ok(false);
            };
            self.charge(r.len())?;
            if !seen.insert(r) {
                return Ok(false);
            }
            return match r.strip_prefix('#').and_then(|path| root.pointer(path)) {
                Some(target) => self.node(target, root, seen, depth + 1),
                None => Ok(false),
            };
        }
        let ty = s.get("type");
        if ty.and_then(Value::as_str) == Some("string")
            || self.lists(ty, |t| t.as_str() == Some("string"))?
        {
            return Ok(true);
        }
        for k in ["oneOf", "anyOf"] {
            for alt in s.get(k).and_then(Value::as_array).into_iter().flatten() {
                if self.node(alt, root, seen, depth + 1)? {
                    return Ok(true);
                }
            }
        }
        if let Some(all) = s.get("allOf").and_then(Value::as_array) {
            let mut every = true;
            for component in all {
                if !self.node(component, root, seen, depth + 1)? {
                    every = false;
                    break;
                }
            }
            if every {
                return Ok(true);
            }
        }
        if s.get("const").is_some_and(Value::is_string)
            || self.lists(s.get("enum"), Value::is_string)?
            || ["pattern", "minLength", "maxLength"]
                .iter()
                .any(|k| s.contains_key(*k))
        {
            return Ok(true);
        }
        Ok(s.get("format")
            .and_then(Value::as_str)
            .is_some_and(|f| STRING_FORMATS.contains(&f) || f.starts_with("uuid")))
    }
}

/// What the text of an argument is when its schema admits a string: the one
/// rule of every markup that writes a string raw ([`ParamKinds`] here,
/// [`ArgTypes`](crate::glmxml::ArgTypes) for the others, and
/// [`argument_parts`](crate::glmxml::argument_parts), which writes one). The
/// text is the value, byte for byte, whatever else the schema admits: `7` under
/// a union of a string and an integer is the string `7`. The text `null` alone
/// is the JSON null, and only where the schema admits one: the templates write
/// a null argument so, and nothing else would spell it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RawText {
    /// The schema admits no null.
    Always,
    /// The schema admits a null beside the string.
    OrNull,
}

/// What the text of an argument that is still arriving is so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Begun {
    /// A string, whatever follows: it may be released as it arrives.
    Text,
    /// `null`, its value's close after it.
    Null,
    /// It may yet be either.
    Unsettled,
}

impl RawText {
    /// The value whose whole text is `raw`, as JSON text.
    pub(crate) fn json(self, raw: &str) -> String {
        match self {
            RawText::OrNull if raw == NULL => NULL.to_owned(),
            _ => callstream::string(raw),
        }
    }

    /// What `so_far`, the text from the value's first byte on, is; `close` is
    /// the tag that ends the value.
    pub(crate) fn begun(self, so_far: &str, close: &str) -> Begun {
        if self == RawText::Always {
            return Begun::Text;
        }
        match so_far.strip_prefix(NULL) {
            Some(rest) if rest.starts_with(close) => Begun::Null,
            Some(rest) if held(close, rest) => Begun::Unsettled,
            None if held(NULL, so_far) => Begun::Unsettled,
            _ => Begun::Text,
        }
    }
}

/// The text of a null argument.
pub(crate) const NULL: &str = "null";

/// The keywords that name a value's types beside `type`.
const TYPING: [&str; 5] = ["const", "enum", "anyOf", "oneOf", "allOf"];

/// The null beside the string, read on the budget the string is.
impl StringReads {
    /// What the text of a parameter is when its `schema` admits a string
    /// ([`StringReads::is_string`]), `None` when it admits none.
    pub(crate) fn text(
        &mut self,
        schema: &Value,
        root: &Value,
    ) -> Result<Option<RawText>, StringUnread> {
        if !self.is_string(schema, root)? {
            return Ok(None);
        }
        let null = self.null(schema, root, &mut HashSet::new(), 0)?;
        Ok(Some(if null == Some(true) {
            RawText::OrNull
        } else {
            RawText::Always
        }))
    }

    /// Whether `schema`, `depth` levels down, admits a null: each keyword that
    /// names types narrows it (`type`, `const`, `enum`, some branch of an
    /// `anyOf` or `oneOf`, every component of an `allOf`), and a schema that
    /// names none admits one, unless a string keyword alone says it is a
    /// string. A `$ref` is followed as [`StringReads::is_string`] follows it,
    /// `seen` the ones this parameter has: one met again is `None`, and adds
    /// nothing to the keyword that holds it, and one that points nowhere in
    /// `root` names no type.
    fn null<'v>(
        &mut self,
        schema: &'v Value,
        root: &'v Value,
        seen: &mut HashSet<&'v str>,
        depth: usize,
    ) -> Result<Option<bool>, StringUnread> {
        if depth > DEPTH_MAX {
            return Err(StringUnread::Deep);
        }
        self.charge(1)?;
        let Some(s) = schema.as_object() else {
            return Ok(Some(*schema != Value::Bool(false)));
        };
        if let Some(r) = s.get("$ref") {
            let r = r.as_str().unwrap_or_default();
            self.charge(r.len())?;
            if !seen.insert(r) {
                return Ok(None);
            }
            return match r.strip_prefix('#').and_then(|path| root.pointer(path)) {
                Some(target) => self.null(target, root, seen, depth + 1),
                None => Ok(Some(true)),
            };
        }
        let typed = match s.get("type") {
            Some(ty) => {
                ty.as_str() == Some(NULL) || self.lists(Some(ty), |t| t.as_str() == Some(NULL))?
            }
            // What is left to say it is a string is a string keyword.
            None if !TYPING.iter().any(|k| s.contains_key(*k)) => {
                !self.node(schema, root, seen, depth)?
            }
            None => true,
        };
        if !typed
            || s.get("const").is_some_and(|c| !c.is_null())
            || (s.get("enum").is_some_and(Value::is_array)
                && !self.lists(s.get("enum"), Value::is_null)?)
        {
            return Ok(Some(false));
        }
        for k in ["anyOf", "oneOf"] {
            let mut branches = None;
            for alt in s.get(k).and_then(Value::as_array).into_iter().flatten() {
                match self.null(alt, root, seen, depth + 1)? {
                    Some(true) => {
                        branches = Some(true);
                        break;
                    }
                    Some(false) => branches = Some(false),
                    None => {}
                }
            }
            if branches == Some(false) {
                return Ok(Some(false));
            }
        }
        for c in s
            .get("allOf")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if self.null(c, root, seen, depth + 1)? == Some(false) {
                return Ok(Some(false));
            }
        }
        Ok(Some(true))
    }
}

/// The parameter of a request's tools whose schema a scan cannot be built from,
/// by its path.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{at}: {why}")]
pub(crate) struct ParamUnread {
    pub(crate) at: String,
    pub(crate) why: StringUnread,
}

impl ParamUnread {
    /// `why` of the property `key` of the tool `tools[index]`, named `name`.
    pub(crate) fn of(index: usize, name: &str, key: &str, why: StringUnread) -> ParamUnread {
        ParamUnread {
            at: format!("tools[{index}].{name}.parameters.properties.{key}"),
            why,
        }
    }

    /// `why` of the arguments the tool `tools[index]`, named `name`, takes and does
    /// not name.
    pub(crate) fn of_others(index: usize, name: &str, why: StringUnread) -> ParamUnread {
        ParamUnread {
            at: format!("tools[{index}].{name}.parameters.additionalProperties"),
            why,
        }
    }
}

/// Why the scans' own constructors (`of_tools`) do not fail: the message of
/// their `expect`.
pub(crate) const READ_BEFORE: &str = "a tool's schema says within the server's bounds what its parameters are: the tools of a \
     request are read by try_of_tools, which gives one past them by name";

/// The `format`s llama.cpp reads as a string.
const STRING_FORMATS: [&str; 8] = [
    "date",
    "time",
    "date-time",
    "uri",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
];

/// One parameter's schema as a [`Kind`]: the raw text when the schema admits a
/// string (`text`, [`StringReads::text`]), a boolean for `type: boolean`, else
/// JSON — the type as the schema wrote it, `none` when it wrote none.
fn kind_of(schema: &Value, text: Option<RawText>) -> Kind {
    if let Some(text) = text {
        return Kind::Text(text);
    }
    if schema.get("type").and_then(Value::as_str) == Some("boolean") {
        return Kind::Bool;
    }
    let ty = match schema.get("type") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("|"),
        _ => "none".to_owned(),
    };
    Kind::Json(ty)
}

/// Streaming scanner over the text after the think span.
#[derive(Clone, Debug)]
pub struct QwenScan {
    kinds: ParamKinds,
    framing: Framing,
    /// Inside a call (its opener, `<tool_call>` or a bare `<function=NAME>`
    /// under [`Framing::Coder`], consumed or held as the call's own text).
    inside: bool,
    /// The open call opened bare, `<function=NAME>` with no `<tool_call>`
    /// before it: its text carries no `<tool_call>` the error or the answer
    /// would show one the model never wrote.
    bare: bool,
    /// A call closed: only the layout between calls may follow, and it is
    /// consumed, never content, as the template writes its calls one newline
    /// apart.
    after_call: bool,
    /// Text not yet decided.
    buf: Marked,
    /// The tags read only where their special tokens wrote them.
    specials: SpecialTags,
    calls: usize,
    read: CallRead,
}

impl QwenScan {
    /// A scanner that types parameters by `kinds` and reads values framed as
    /// `framing` says.
    #[must_use]
    pub fn new(kinds: ParamKinds, framing: Framing) -> Self {
        QwenScan {
            kinds,
            framing,
            inside: false,
            bare: false,
            after_call: false,
            buf: Marked::default(),
            specials: SpecialTags::default(),
            calls: 0,
            read: CallRead::default(),
        }
    }

    /// Reads the tags around a call only where their special tokens wrote
    /// them, for those `tok` holds as one special token.
    pub(crate) fn read_specials(&mut self, tok: &dyn Tokenizer) {
        self.specials = SpecialTags::of(tok, TAGS);
    }

    /// Feeds text; returns the content that may be sent and the calls that
    /// closed.
    pub fn push(&mut self, piece: &str) -> Result<Scanned, QwenXmlError> {
        Ok(self
            .push_stream(piece, &[])?
            .whole(&self.read.call, self.calls))
    }

    /// [`QwenScan::push`] of text whose special tokens' texts are at
    /// `specials` (byte offset and length), reporting the call text as
    /// `advances`, each piece's new arguments, instead of the open call's
    /// whole text.
    pub(crate) fn push_stream(
        &mut self,
        piece: &str,
        specials: &[(usize, usize)],
    ) -> Result<Scanned, QwenXmlError> {
        self.buf.push(piece, specials);
        let mut out = Scanned::default();
        let advances = out.advances.insert(Vec::new());
        loop {
            if self.inside {
                let closed = self.read.advance(
                    &self.buf,
                    &self.specials,
                    self.calls,
                    &self.kinds,
                    self.framing,
                )?;
                let Some((name, arguments, used)) = closed else {
                    self.read.call.send(self.calls, advances);
                    return Ok(out);
                };
                let call = ToolCall {
                    index: self.calls,
                    name,
                    arguments,
                };
                std::mem::take(&mut self.read).call.close(&call, advances);
                out.calls.push(call);
                self.calls += 1;
                self.buf.take_front(used);
                self.inside = false;
                self.after_call = true;
            } else if self.after_call {
                let ws = self.buf.text.len() - self.buf.text.trim_start().len();
                if held(CALL_OPEN, &self.buf.text[ws..]) {
                    return Ok(out);
                }
                if self.specials.at(&self.buf, ws, CALL_OPEN) {
                    self.buf.take_front(ws + CALL_OPEN.len());
                    self.inside = true;
                    self.bare = false;
                    self.after_call = false;
                } else {
                    // Text after the calls: it stays content, its leading
                    // whitespace with it.
                    self.after_call = false;
                }
            } else {
                // Before the first call: `<tool_call>` opens one, and a
                // template that teaches no think span ([`Framing::Coder`])
                // also lets the call open bare, `<function=NAME>` naming a
                // tool of the request — whichever the text holds first.
                let bare_first = self.calls == 0 && matches!(self.framing, Framing::Coder);
                let call = self.specials.find(&self.buf, CALL_OPEN);
                let bare = bare_first
                    .then(|| bare_open(&self.buf.text, &self.kinds))
                    .flatten()
                    .filter(|b| call.is_none_or(|a| *b < a));
                if let Some(at) = bare {
                    self.buf.take_text_into(at, &mut out.content);
                    self.inside = true;
                    self.bare = true;
                } else if let Some(at) = call {
                    self.buf.take_text_into(at, &mut out.content);
                    self.buf.take_front(CALL_OPEN.len());
                    self.inside = true;
                    self.bare = false;
                } else {
                    let bare = if bare_first {
                        bare_suffix(&self.buf.text, &self.kinds)
                    } else {
                        0
                    };
                    let hold = partial_suffix(&self.buf.text, CALL_OPEN).max(bare);
                    let upto = self.buf.text.len() - hold;
                    self.buf.take_text_into(upto, &mut out.content);
                    return Ok(out);
                }
            }
        }
    }

    /// Releases what is held at the end of the stream; a call still open is
    /// an error (the markup error its text already shows, else
    /// [`QwenXmlError::Unterminated`]), an incomplete opening tag is text,
    /// and the whitespace a closed call's layout left is nothing.
    pub fn finish(&mut self) -> Result<Scanned, QwenXmlError> {
        if self.inside {
            parse_call(
                &self.buf,
                &self.specials,
                self.calls,
                &self.kinds,
                self.framing,
                true,
            )?;
        }
        let rest = std::mem::take(&mut self.buf).text;
        if self.inside {
            return Err(QwenXmlError::Unterminated {
                index: self.calls,
                // A call that opened bare carries no `<tool_call>` its text
                // would show one the model never wrote.
                text: if self.bare {
                    rest
                } else {
                    format!("{CALL_OPEN}{rest}")
                },
            });
        }
        if self.after_call && rest.trim().is_empty() {
            return Ok(Scanned::default());
        }
        Ok(Scanned {
            content: rest,
            ..Scanned::default()
        })
    }
}

/// Where a first call opens bare in `text`: `<function=NAME>` whole, its name
/// one the request's tools hold — llama.cpp's trigger literals carry each
/// tool's name, so an opener naming nothing the tools do is no trigger.
/// `None` when no whole opener has come, the text left to hold
/// ([`bare_suffix`]).
fn bare_open(text: &str, kinds: &ParamKinds) -> Option<usize> {
    let mut from = 0;
    while let Some(n) = text[from..].find(FUNCTION_OPEN) {
        let at = from + n;
        let name = &text[at + FUNCTION_OPEN.len()..];
        // The name is still arriving: the opener may yet name a tool.
        let end = name.find('>')?;
        if kinds.names(&name[..end]) {
            return Some(at);
        }
        from = at + 1;
    }
    None
}

/// How many of `text`'s trailing bytes a bare first call may still need: a
/// partial `<function=`, or one whose name is still arriving and may yet
/// name a tool of the request.
fn bare_suffix(text: &str, kinds: &ParamKinds) -> usize {
    let mut hold = partial_suffix(text, FUNCTION_OPEN);
    if let Some(at) = text.rfind(FUNCTION_OPEN) {
        let name = &text[at + FUNCTION_OPEN.len()..];
        if !name.contains('>') && kinds.may_name(name) {
            hold = hold.max(text.len() - at);
        }
    }
    hold
}

/// The JSON spelling of a boolean parameter's text: `true` or `false` in either case, as the Qwen3-Coder reference
/// parser reads one (a model that writes Python's `True` is understood), with JSON's whitespace around it allowed.
/// Anything else is no boolean: the reference's `false` for it would be a guess.
fn boolean(raw: &str) -> Option<&'static str> {
    let word = raw.trim_matches([' ', '\t', '\n', '\r']);
    if word.eq_ignore_ascii_case("true") {
        Some("true")
    } else if word.eq_ignore_ascii_case("false") {
        Some("false")
    } else {
        None
    }
}

/// The text to write into `arguments` for a parameter no schema describes: the
/// value its text is as JSON, else the text as a string.
fn undeclared(raw: &str) -> String {
    match json_value(raw) {
        Some(value) => value.into_owned(),
        None => Value::from(raw).to_string(),
    }
}

/// The text to write into `arguments` for a JSON-typed parameter: `raw` as the
/// model wrote it when it parses, else the same text with every control
/// character U+0000–U+001F inside a string literal escaped (`\n`, `\r`, `\t`
/// for those, `\u00XX` for the rest; the raw byte is not JSON, its meaning
/// still the character itself) when that parses, else none: no JSON, and a
/// value for it would be a guess.
fn json_value(raw: &str) -> Option<Cow<'_, str>> {
    if serde_json::from_str::<Value>(raw).is_ok() {
        return Some(Cow::Borrowed(raw));
    }
    let mut escaped = String::with_capacity(raw.len());
    let mut in_string = false;
    let mut after_backslash = false;
    for c in raw.chars() {
        if !in_string {
            in_string = c == '"';
        } else if after_backslash {
            after_backslash = false;
        } else {
            match c {
                '\\' => after_backslash = true,
                '"' => in_string = false,
                '\n' => {
                    escaped.push_str("\\n");
                    continue;
                }
                '\r' => {
                    escaped.push_str("\\r");
                    continue;
                }
                '\t' => {
                    escaped.push_str("\\t");
                    continue;
                }
                c @ '\0'..='\u{1f}' => {
                    escaped.push_str(&format!("\\u{:04x}", u32::from(c)));
                    continue;
                }
                _ => {}
            }
        }
        escaped.push(c);
    }
    serde_json::from_str::<Value>(&escaped)
        .is_ok()
        .then_some(Cow::Owned(escaped))
}

/// The first characters of `s`, for an error.
fn quote(s: &str) -> String {
    s.chars().take(QUOTE).collect()
}

/// One call, the text after `<tool_call>`, at the start of `m`: its function
/// name, its parameters as a JSON object's text, and the bytes it took
/// through `</tool_call>`. `Ok(None)` when the text so far can only be the
/// start of a call. An error that quotes the text after the fault waits for
/// a full quote, or for the stream's `end`, so its message does not depend
/// on where the stream was cut. Whitespace between the tags is skipped (the template
/// writes a newline after each); where a value starts and ends is the
/// `framing`'s: under [`Framing::Lines`] the newline that opens a value is not
/// whitespace between tags but the value's own boundary, under
/// [`Framing::Compact`] the value is the bytes between its tags. Its
/// `</tool_call>` is the one `specials` reads as the marker.
fn parse_call(
    m: &Marked,
    specials: &SpecialTags,
    index: usize,
    kinds: &ParamKinds,
    framing: Framing,
    end: bool,
) -> Result<Option<(String, String, usize)>, QwenXmlError> {
    let s = m.text.as_str();
    let settled = |found: &str| end || found.chars().nth(QUOTE - 1).is_some();
    let lead = s.len() - s.trim_start().len();
    let rest = &s[lead..];
    if held(FUNCTION_OPEN, rest) {
        return Ok(None);
    }
    let Some(body) = rest.strip_prefix(FUNCTION_OPEN) else {
        if !settled(rest) {
            return Ok(None);
        }
        return Err(QwenXmlError::NoFunction {
            index,
            found: quote(rest),
        });
    };
    let Some(name_end) = body.find('>') else {
        return Ok(None);
    };
    let name = &body[..name_end];
    if name.is_empty() || name.contains(['<', '\n', '"']) {
        return Err(QwenXmlError::NoName {
            index,
            found: quote(&rest[..FUNCTION_OPEN.len() + name_end + 1]),
        });
    }
    if !kinds.names(name) {
        return Err(QwenXmlError::UnknownFunction {
            index,
            name: name.to_owned(),
        });
    }
    let unexpected = |expected, found: &str| QwenXmlError::Unexpected {
        index,
        name: name.to_owned(),
        expected,
        found: quote(found),
    };
    let mut params: Vec<(&str, String)> = Vec::new();
    let mut at = lead + FUNCTION_OPEN.len() + name_end + 1;
    loop {
        let tail = &s[at..];
        let ws = tail.len() - tail.trim_start().len();
        let rest = &tail[ws..];
        if held(PARAM_OPEN, rest) || held(FUNCTION_CLOSE, rest) {
            return Ok(None);
        }
        if let Some(after) = rest.strip_prefix(FUNCTION_CLOSE) {
            let ws2 = after.len() - after.trim_start().len();
            let rest = &after[ws2..];
            if held(CALL_CLOSE, rest) {
                return Ok(None);
            }
            if !specials.at(m, s.len() - rest.len(), CALL_CLOSE) {
                if !settled(rest) {
                    return Ok(None);
                }
                return Err(unexpected(CALL_CLOSE, rest));
            }
            at += ws + FUNCTION_CLOSE.len() + ws2 + CALL_CLOSE.len();
            break;
        }
        let Some(p) = rest.strip_prefix(PARAM_OPEN) else {
            if !settled(rest) {
                return Ok(None);
            }
            return Err(unexpected("a parameter or the function's close", rest));
        };
        let Some(key_end) = p.find('>') else {
            return Ok(None);
        };
        let key = &p[..key_end];
        if key.is_empty() || key.contains(['<', '\n', '"']) {
            return Err(unexpected(
                "a parameter name after <parameter=",
                &rest[..PARAM_OPEN.len() + key_end + 1],
            ));
        }
        let open = &p[key_end + 1..];
        let Some(v) = open.strip_prefix(framing.value_open()) else {
            if open.is_empty() || !settled(rest) {
                return Ok(None);
            }
            return Err(unexpected("a newline after <parameter=KEY>", rest));
        };
        let Some(val_end) = v.find(framing.value_close()) else {
            return Ok(None);
        };
        let raw = &v[..val_end];
        if params.iter().any(|(k, _)| *k == key) {
            return Err(QwenXmlError::DuplicateParameter {
                index,
                name: name.to_owned(),
                key: key.to_owned(),
            });
        }
        let value = match kinds.kind(name, key) {
            Some(Kind::Text(text)) => text.json(raw),
            Some(Kind::Undeclared) => undeclared(raw),
            Some(Kind::Bool) => {
                boolean(raw)
                    .map(str::to_owned)
                    .ok_or_else(|| QwenXmlError::NotBoolean {
                        index,
                        name: name.to_owned(),
                        key: key.to_owned(),
                        value: quote(raw),
                    })?
            }
            Some(Kind::Json(ty)) => match json_value(raw) {
                // The value as the model wrote it, as llama-server writes a
                // typed value back; a re-serialization would respell it.
                Some(value) => value.into_owned(),
                None => {
                    return Err(QwenXmlError::NotJson {
                        index,
                        name: name.to_owned(),
                        key: key.to_owned(),
                        ty: ty.clone(),
                        value: quote(raw),
                    });
                }
            },
            None => {
                return Err(QwenXmlError::UnknownParameter {
                    index,
                    name: name.to_owned(),
                    key: key.to_owned(),
                });
            }
        };
        params.push((key, value));
        at += ws
            + PARAM_OPEN.len()
            + key_end
            + 1
            + framing.value_open().len()
            + val_end
            + framing.value_close().len();
    }
    let fields: Vec<String> = params
        .iter()
        .map(|(k, v)| format!("{}:{v}", Value::String((*k).to_owned())))
        .collect();
    Ok(Some((
        name.to_owned(),
        format!("{{{}}}", fields.join(",")),
        at,
    )))
}

/// The cursor and argument text of the active call. Only a value's undecided
/// delimiter suffix is searched again when more text arrives.
#[derive(Clone, Debug, Default)]
struct CallRead {
    at: usize,
    call: Reading,
    value: Option<OpenValue>,
}

/// The value being read.
#[derive(Clone, Debug)]
struct OpenValue {
    key: String,
    /// Where the value starts.
    start: usize,
    /// How far its close has been searched for.
    searched: usize,
    /// Its text is written into the arguments as it arrives, the key and the
    /// opening quote before it.
    streams: bool,
}

impl CallRead {
    fn advance(
        &mut self,
        m: &Marked,
        specials: &SpecialTags,
        index: usize,
        kinds: &ParamKinds,
        framing: Framing,
    ) -> Result<Option<(String, String, usize)>, QwenXmlError> {
        let s = m.text.as_str();
        if self.call.name.is_none() {
            let rest = s.trim_start();
            let Some(body) = rest.strip_prefix(FUNCTION_OPEN) else {
                return parse_call(m, specials, index, kinds, framing, false);
            };
            let Some(end) = body.find('>') else {
                return Ok(None);
            };
            let name = &body[..end];
            if name.is_empty() || name.contains(['<', '\n', '"']) || !kinds.names(name) {
                return parse_call(m, specials, index, kinds, framing, false);
            }
            self.call.name = Some(name.to_owned());
            self.call.args.push('{');
            self.at = s.len() - body.len() + end + 1;
        }
        loop {
            if let Some(v) = &mut self.value {
                let close = framing.value_close();
                let kind = kinds.kind(self.call.name.as_deref().unwrap_or_default(), &v.key);
                if let Some(Kind::Text(text)) = kind
                    && !v.streams
                {
                    match text.begun(&s[v.start..], close) {
                        Begun::Unsettled => return Ok(None),
                        Begun::Null => {}
                        Begun::Text => {
                            callstream::Args::key(&mut self.call.args, &v.key);
                            self.call.args.push('"');
                            v.streams = true;
                        }
                    }
                }
                let args = v.streams.then_some(&mut self.call.args);
                let Some(end) = read_value(s, &mut v.searched, close, CALL_CLOSE, args) else {
                    return Ok(None);
                };
                if v.streams {
                    self.call.args.push('"');
                } else {
                    callstream::Args::key(&mut self.call.args, &v.key);
                    let raw = &s[v.start..end];
                    match kind {
                        Some(Kind::Bool) => match boolean(raw) {
                            Some(word) => self.call.args.push_str(word),
                            None => return parse_call(m, specials, index, kinds, framing, false),
                        },
                        Some(Kind::Text(text)) => self.call.args.push_str(&text.json(raw)),
                        Some(Kind::Undeclared) => self.call.args.push_str(&undeclared(raw)),
                        Some(Kind::Json(_)) => match json_value(raw) {
                            Some(value) => self.call.args.push_str(&value),
                            None => return parse_call(m, specials, index, kinds, framing, false),
                        },
                        None => return parse_call(m, specials, index, kinds, framing, false),
                    }
                }
                self.at = end + close.len();
                self.value = None;
            }
            let rest = s[self.at..].trim_start();
            let Some(p) = rest.strip_prefix(PARAM_OPEN) else {
                if held(PARAM_OPEN, rest)
                    || held(FUNCTION_CLOSE, rest)
                    || rest
                        .strip_prefix(FUNCTION_CLOSE)
                        .is_some_and(|tail| held(CALL_CLOSE, tail.trim_start()))
                {
                    return Ok(None);
                }
                return parse_call(m, specials, index, kinds, framing, false);
            };
            let Some(end) = p.find('>') else {
                return Ok(None);
            };
            let key = &p[..end];
            if key.is_empty()
                || key.contains(['<', '\n', '"'])
                || kinds
                    .kind(self.call.name.as_deref().unwrap_or_default(), key)
                    .is_none()
            {
                return parse_call(m, specials, index, kinds, framing, false);
            }
            let Some(v) = p[end + 1..].strip_prefix(framing.value_open()) else {
                return parse_call(m, specials, index, kinds, framing, false);
            };
            let start = s.len() - v.len();
            self.value = Some(OpenValue {
                key: key.to_owned(),
                start,
                searched: start,
                streams: false,
            });
        }
    }
}

/// The call this markup spells, as the parts structured output forces: the
/// inverse of [`QwenScan`]. `<function=NAME>` with a `<parameter=KEY>` block
/// per parameter as the object rule writes them — the required ones, in the
/// schema's order, then the optional ones, each of which may be left out
/// (watched, in any order, [`Fun::parameters`]) — each value written as the schema reads it (raw text for a string, JSON
/// for the rest) and framed as `framing` says ([`Framing::Lines`] a line
/// each, [`Framing::Compact`] none between the tags, as the compact
/// template writes them). The opener is `<tool_call>`.
pub(crate) fn call_parts(
    framing: Framing,
    funs: &[Fun<'_>],
    mode: CallMode,
) -> Result<Call, Refusal> {
    let ends = Ends {
        close: framing.value_close(),
        never: &[],
    };
    let block = |a: &Arg<'_>| -> Result<Vec<Part>, Refusal> {
        let mut parts = vec![Part::Text(format!(
            "{PARAM_OPEN}{}>{}",
            a.key,
            framing.value_open()
        ))];
        parts.extend(match a.takes {
            // A boolean's text is one of the two and nothing else, whatever
            // more a widened schema admits. A watched call may write Python's
            // spelling, which the scan reads ([`boolean`]).
            Takes::Boolean => match value(&a.schema, Style::Raw(ends), &a.path, Fit::Exact) {
                Ok(parts)
                    if !a.fit.widens()
                        || ["const", "enum"].iter().any(|k| a.schema.get(k).is_some()) =>
                {
                    parts
                }
                exact => {
                    if let Err(refused) = exact {
                        a.fit.pass(refused)?;
                    }
                    let words = ["true", "false", "True", "False"];
                    vec![Part::Any(
                        words.map(|w| vec![Part::Text(w.to_owned())]).to_vec(),
                    )]
                }
            },
            // The scan reads a value of no type as JSON too.
            Takes::Untyped if a.fit.widens() => {
                value(&a.schema, Style::JsonInMarkup(ends), &a.path, a.fit)?
            }
            _ => argument_parts(a, ends)?,
        });
        parts.push(Part::Text(framing.value_close().to_owned()));
        Ok(parts)
    };
    // A parameter the tool does not name, where its schema admits one: its name
    // up to the `>` that ends it, and its value, which the scan reads as the JSON
    // it parses as or as text.
    let other = |u: Undeclared<'_>| -> Result<Vec<Part>, Refusal> {
        let mut parts = vec![
            Part::Text(PARAM_OPEN.to_owned()),
            u.name(Ends {
                close: ">",
                never: &["<", "\n", "\""],
            }),
            Part::Text(format!(">{}", framing.value_open())),
        ];
        parts.extend(undeclared_parts(&u, ends)?);
        parts.push(Part::Text(framing.value_close().to_owned()));
        Ok(parts)
    };
    let body = call(
        mode,
        funs,
        &format!("\n{FUNCTION_OPEN}"),
        str::to_owned,
        |f| {
            let mut parts = vec![Part::Text(">\n".to_owned())];
            let close = format!("{FUNCTION_CLOSE}\n{CALL_CLOSE}");
            parts.extend(f.parameters(Order::Schema, "", &close, &block, &other)?);
            Ok(parts)
        },
    )?;
    Ok(Call::opened(CALL_OPEN, mode, body))
}
