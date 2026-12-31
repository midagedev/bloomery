//! A request's fields as a program of text.
//!
//! The JSON-schema subset (draft 2020-12 keywords, annotations ignored):
//! - `type: object` with `properties`: the properties `required` names are
//!   each written, in the schema's order, then the others in order, each of
//!   which may be left out — llama.cpp's object rule
//!   (`json-schema-to-grammar.cpp` `_build_object_rule`). `required` may
//!   only name properties; `additionalProperties` is accepted (none are
//!   written).
//! - `type: string`, with an optional `maxLength`: a free string.
//! - `type: integer` and `type: number`: a free JSON number; `type: boolean`
//!   and `type: null`.
//! - `type: array` with `items`: any count of items, each of the `items`
//!   schema.
//! - `anyOf`: one of its schemas.
//! - `$ref` into the schema itself (`#` or a JSON pointer after it, such as
//!   `#/$defs/name`): the schema it points to, written out where it stands;
//!   `$defs` and `definitions` hold such schemas and constrain nothing. A
//!   `$ref` met again inside the schema it points to is a refusal.
//! - `enum` of strings, of integers or of booleans (one kind), and `const` of
//!   one of those.
//! - How deep a schema goes and how many options, properties and schemas one of
//!   its keywords holds is bounded ([`super::limits`]).
//! - Any other keyword (`oneOf`, `allOf`, `pattern`, `minLength`, `minItems`,
//!   `minimum`, `format`, ...) is a refusal naming it and its path.
//!
//! A watched call (`tool_choice: auto`) reads the same schemas with nothing
//! outside the subset refused ([`Fit::Widened`]): such a node is read as one
//! that admits every value it does, and the rest of the request is held as
//! ever.
//! - A keyword that narrows is passed over and the rest of the node read, its
//!   `type` with it. `oneOf` is an `anyOf`, a list of types one of them,
//!   `nullable: true` the node or null.
//! - An array that does not say what every item is holds any JSON values, and
//!   an object that names no property is any JSON object.
//! - An object's properties come in any order, each at most once, every
//!   required one before its end ([`Set`]): a name masked for its place leaves
//!   the pick to the names that are left, and its value goes to one of those.
//! - Beside them it writes members of other names wherever its schema may hold
//!   some ([`others`]), each of the schema `additionalProperties` gives, or any
//!   where it is absent: JSON Schema takes them, and the client reads what the
//!   model wrote.
//! - Its JSON takes whitespace where JSON has it, and an integer any spelling of
//!   one.
//! - A node none of this reads (`allOf`, `not` or `if` with no `type`, a `$ref`
//!   met again inside its own schema, an `enum` of arrays, no `type`) is any
//!   JSON value; written raw, any text.
//!
//! What was passed over first is kept for the request's log line
//! ([`Asked::unheld`]).
//!
//! A schema that contradicts itself or JSON Schema (a `type` that is no type,
//! a `required` naming nothing, a `$ref` that points nowhere, ...) is
//! refused apart from that, by [`valid`] and before any of this reads it: the
//! compiler refuses or widens what is outside the subset,
//! [`Refusal::outside_subset`], and a node outside it never hides an invalid
//! one.
//!
//! `response_format` `json_object` asks for any JSON object with at least one
//! member, written in the same style ([`program::json_object`]).
//!
//! The exact reading's JSON text is compact with one space after `:` and `,`. A
//! `<` in a JSON string's text (a constant, an enum option, a property name) is
//! written as `\u003c`. A free JSON string takes JSON's escapes; inside a tool call's
//! markup it spells none of the tags the format's scan reads there
//! ([`Style::JsonInMarkup`]: `</tool_call>` in Hermes' call, a raw value's
//! close in an object one holds), and in a reply the request's tool-call scan
//! reads it takes no `<` at all ([`SCANNED`]; `\u003c` writes one), so the
//! text never spells a tag a chat format's scanner looks for; a free string in
//! a reply no scan reads, or in a call whose scan ends the arguments by the
//! JSON itself, may hold any text. A raw string literal (a tool argument in a
//! format that writes strings unquoted) holding a `<` is a refusal. A tool
//! call's arguments use the same subset, written in the style the chat format
//! reads; its parameters are read as one object by [`value`].

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::Refusal;
use super::limits::{BRANCHES_MAX, DEPTH_MAX, ENUM_MAX, PLACES_MAX};
use super::program::{self, Alt, Constraint, Env, Opener, Part, Style};
use super::raw::Ends;
use super::set::{Member, Names, Set};
use super::vocab::Vocab;
use crate::dsml::{self, ToolFormat, parses_tools};
use crate::engine::Tokenizer;
use crate::http::MAX_BODY;
use crate::reasoning::ThinkTags;

mod valid;

/// Keywords the subset reads, besides the annotations.
const READ: [&str; 9] = [
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "maxLength",
    "items",
    "anyOf",
];

/// Keywords that hold schemas a `$ref` points to and constrain nothing.
const DEFS: [&str; 2] = ["$defs", "definitions"];

/// The schemas a schema may hold once its `$ref`s are written out.
const MAX_SCHEMAS: usize = 4096;

/// The schemas the tools of one watched request may hold together, once their
/// `$ref`s are written out: each takes 2 to 4 KB while it is compiled, so these
/// bound a request at some 130 MB. What is past them is any value.
const WATCHED_SCHEMAS: usize = 8 * MAX_SCHEMAS;

/// What the written-out schemas of one request may take together.
struct Budget {
    /// The bytes left of [`MAX_BODY`].
    bytes: usize,
    /// The schemas left; each schema has its own [`MAX_SCHEMAS`] too.
    schemas: usize,
}

impl Budget {
    fn new(fit: Fit<'_>) -> Budget {
        Budget {
            bytes: MAX_BODY,
            schemas: if fit.widens() {
                WATCHED_SCHEMAS
            } else {
                usize::MAX
            },
        }
    }
}

/// Keywords that describe a schema and constrain nothing.
const ANNOTATIONS: [&str; 10] = [
    "title",
    "description",
    "$schema",
    "$id",
    "$comment",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
];

/// What the fields are read against.
pub(crate) struct Ask<'a> {
    pub tok: &'a dyn Tokenizer,
    pub vocab: &'a Arc<Vocab>,
    pub format: ToolFormat,
    /// The tags of the model's think span: a prompt that left the span open
    /// has it closed with `think.close` before the program. A JSON document's prompt
    /// is closed already where the template can be asked for no thinking
    /// (`api::Ending::NoThinking`); the close is for a template that cannot.
    pub think: ThinkTags,
}

/// The refusal of the request field at `path`, its message led by the path.
pub(crate) fn refuse(path: &str, message: impl std::fmt::Display) -> Refusal {
    Refusal {
        field: Some(path.to_owned()),
        ..Refusal::invalid(format!("{path}: {message}"))
    }
}

/// The refusal of a valid request the compiler does not serve
/// ([`Refusal::outside_subset`]), the field's path leading its message.
pub(crate) fn outside(path: &str, message: impl std::fmt::Display) -> Refusal {
    Refusal {
        outside_subset: true,
        ..refuse(path, message)
    }
}

/// How a node outside the subset is read.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Fit<'a> {
    /// Refused by name: a forced call's and a JSON reply's, which promise the
    /// schema.
    Exact,
    /// As something that admits every value the node does: a watched call's,
    /// which holds the markup whatever the schema says. A keyword that narrows
    /// is passed over and the rest of the node read; a node nothing is left of
    /// is any JSON value.
    Widened(&'a Widened),
}

/// The first thing a widened reading passed over, as the refusal the exact
/// reading makes of it.
#[derive(Debug, Default)]
pub(crate) struct Widened(OnceCell<String>);

impl Widened {
    /// The message of it, `None` where every node was read exactly.
    fn first(&self) -> Option<&str> {
        self.0.get().map(String::as_str)
    }
}

impl Fit<'_> {
    pub(crate) fn widens(self) -> bool {
        matches!(self, Fit::Widened(_))
    }

    /// Whether what it passed over first is known, so nothing more is noted.
    fn noted(self) -> bool {
        matches!(self, Fit::Widened(w) if w.first().is_some())
    }

    /// Refuses what stands at `path` as outside the subset, or notes it and
    /// goes on: what follows is the wider reading.
    fn outside<M: std::fmt::Display>(
        self,
        path: &str,
        message: impl FnOnce() -> M,
    ) -> Result<(), Refusal> {
        match self {
            Fit::Exact => Err(outside(path, message())),
            Fit::Widened(w) => {
                w.0.get_or_init(|| outside(path, message()).message);
                Ok(())
            }
        }
    }

    /// [`Fit::outside`] of a refusal already made. One that is not of the
    /// subset stays a refusal.
    pub(crate) fn pass(self, refusal: Refusal) -> Result<(), Refusal> {
        match self {
            Fit::Widened(w) if refusal.outside_subset => {
                w.0.get_or_init(|| refusal.message);
                Ok(())
            }
            _ => Err(refusal),
        }
    }
}

fn type_of(v: &Value) -> &'static str {
    ::embed::request::json_type(v)
}

/// The text a JSON string body spells `s` as: the escapes of its characters,
/// without the quotes, and a `<` as `\u003c`. `/v1/systemone` cuts each option of a
/// question with the same text, so one function owns it.
pub(super) fn json_inner(s: &str) -> String {
    ::decision::generative::json_body(s)
}

/// A scalar a choice or a constant can take.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Scalar {
    Str(String),
    Int(i128),
    Bool(bool),
}

impl Scalar {
    /// The scalar `v` is, where the compiler can write it.
    fn read(v: &Value) -> Option<Scalar> {
        match v {
            Value::String(s) => Some(Scalar::Str(s.clone())),
            Value::Bool(b) => Some(Scalar::Bool(*b)),
            Value::Number(n) => n
                .as_i64()
                .map(i128::from)
                .or_else(|| n.as_u64().map(i128::from))
                .map(Scalar::Int),
            _ => None,
        }
    }

    fn of(v: &Value, path: &str) -> Result<Scalar, Refusal> {
        Scalar::read(v).ok_or_else(|| match v {
            Value::Number(n) => outside(
                path,
                format!(
                    "the number {n} is not an integer: only strings, integers and booleans can be chosen or fixed"
                ),
            ),
            other => outside(
                path,
                format!(
                    "a {} cannot be chosen or fixed: only strings, integers and booleans can",
                    type_of(other)
                ),
            ),
        })
    }

    fn kind(&self) -> &'static str {
        match self {
            Scalar::Str(_) => "string",
            Scalar::Int(_) => "integer",
            Scalar::Bool(_) => "boolean",
        }
    }

    /// The text between a string's quotes, or a number's or boolean's whole
    /// text.
    fn body(&self, style: Style) -> String {
        match self {
            Scalar::Str(s) if style.is_json() => json_inner(s),
            Scalar::Str(s) => s.clone(),
            Scalar::Int(i) => i.to_string(),
            Scalar::Bool(b) => b.to_string(),
        }
    }

    /// Whether the value is written between quotes.
    fn quoted(&self, style: Style) -> bool {
        matches!(self, Scalar::Str(_)) && style.is_json()
    }
}

/// Whether a node's value is text: what the chat formats read as a raw
/// string. A `type: string`, a string `const` or a string `enum`.
pub(crate) fn is_text(node: &Value) -> bool {
    node.get("type").and_then(Value::as_str) == Some("string")
        || node.get("const").is_some_and(Value::is_string)
        || node
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|e| e.iter().any(Value::is_string))
}

/// Refuses a keyword the node's kind does not read.
fn only(
    o: &Map<String, Value>,
    kind: &str,
    allowed: &[&str],
    path: &str,
    fit: Fit<'_>,
) -> Result<(), Refusal> {
    match o
        .keys()
        .find(|k| !allowed.contains(&k.as_str()) && !ANNOTATIONS.contains(&k.as_str()))
    {
        Some(k) => fit.outside(path, || {
            format!("the keyword \"{k}\" is not supported by this server beside {kind}")
        }),
        None => Ok(()),
    }
}

/// Any value, where a widened reading has nothing narrower: any JSON value, or,
/// written raw, any text, which every chat format that writes a value raw reads
/// as one.
fn any(style: Style) -> Vec<Part> {
    match style {
        Style::Json | Style::JsonInMarkup(_) => vec![program::spaced_value(style)],
        Style::Raw(_) => vec![Part::Free { max: None, style }],
    }
}

/// `node` as the parts that write one value of it. `style` is how a string is
/// written: quoted and escaped (JSON, in a reply of its own or inside a chat
/// format's markup), or as the raw text a chat format's string argument holds.
/// The schema is one [`valid`] passed, so this meets only what is outside the
/// subset beside what it writes, and `fit` says what becomes of that. A
/// widened node is read by the first of these it has: a `const` or `enum` of
/// scalars, its one `type`, a list of types, an `anyOf` or `oneOf`; and as any
/// value when it has none.
pub(crate) fn value(
    node: &Value,
    style: Style,
    path: &str,
    fit: Fit<'_>,
) -> Result<Vec<Part>, Refusal> {
    let o = match node {
        Value::Object(o) => o,
        // `true` and `false` are schemas too, which the compiler does not read.
        Value::Bool(_) => {
            fit.outside(
                path,
                || "a boolean schema is not supported by this server: write an object",
            )?;
            return Ok(any(style));
        }
        other => unreachable!(
            "valid::schema passed {path}, a {} where a schema is an object or a boolean",
            type_of(other)
        ),
    };
    let parts = keyed(node, o, style, path, fit)?;
    // Text written raw has no null of its own: the format says how it writes
    // one ([`Leaf::is_null`]).
    let text = matches!(style, Style::Raw(_)) && is_text(node);
    if fit.widens() && nullable(o) && !text {
        return Ok(vec![Part::Any(vec![
            parts,
            vec![Part::Text("null".to_owned())],
        ])]);
    }
    Ok(parts)
}

/// Whether `o` admits a null beside its type in OpenAPI's own word, which tools
/// written from such a description carry.
fn nullable(o: &Map<String, Value>) -> bool {
    o.get("nullable") == Some(&Value::Bool(true))
}

/// [`value`] of the object `o` that `node` is, by its keywords.
fn keyed(
    node: &Value,
    o: &Map<String, Value>,
    style: Style,
    path: &str,
    fit: Fit<'_>,
) -> Result<Vec<Part>, Refusal> {
    if let Some(k) = o
        .keys()
        .find(|k| !READ.contains(&k.as_str()) && !ANNOTATIONS.contains(&k.as_str()))
    {
        fit.outside(path, || {
            format!(
                "the keyword \"{k}\" is not supported by this server (read: {}, and annotations)",
                READ.join(", ")
            )
        })?;
    }
    let ty = o.get("type").and_then(Value::as_str);
    if let Some(v) = o.get("type").filter(|_| ty.is_none()) {
        assert!(
            valid::type_list(v),
            "valid::schema passed {path}'s type {v}"
        );
        fit.outside(
            path,
            || "a list of types is not supported by this server: write one type",
        )?;
    }
    if matches!(style, Style::Raw(_)) && raw_literal_holds_tag(o) {
        fit.outside(path, || {
            "raw string literals cannot contain '<': the chat format reads the value up to its \
             closing tag"
        })?;
    }
    if let Some(c) = o.get("const") {
        only(o, "const", &["const", "type"], path, fit)?;
        let one = std::slice::from_ref(c);
        if let Some(parts) = chosen(constant(c, ty, style, path), one, style, path, fit)? {
            return Ok(parts);
        }
    }
    if let Some(e) = o.get("enum") {
        only(o, "enum", &["enum", "type"], path, fit)?;
        let items = e
            .as_array()
            .filter(|a| !a.is_empty())
            .expect("valid::schema passed an enum that is a non-empty array");
        if let Some(parts) = chosen(enumeration(items, ty, style, path), items, style, path, fit)? {
            return Ok(parts);
        }
    }
    if let Some(all) = branches(node, path, fit) {
        only(o, "anyOf", &["anyOf"], path, fit)?;
        return any_of(&all, style, path, fit);
    }
    let Some(ty) = ty else {
        fit.outside(
            path,
            || "a schema needs a type, an enum or a const to be served",
        )?;
        return Ok(any(style));
    };
    typed(o, ty, style, path, fit)
}

/// `exact`, what the exact reading of a `const` or an `enum` makes of its
/// `values`, or, widened, each of them as a text of its own ([`literals`]):
/// where the exact reading refuses them, and where one's text begins another's,
/// which a choice among ids cannot tell apart. `None` where that has no reading
/// either and the node's other keywords are left to say what it is.
fn chosen(
    exact: Result<Vec<Part>, Refusal>,
    values: &[Value],
    style: Style,
    path: &str,
    fit: Fit<'_>,
) -> Result<Option<Vec<Part>>, Refusal> {
    let parts = match exact {
        Ok(parts) if !fit.widens() => return Ok(Some(parts)),
        Ok(parts) => Some(parts),
        Err(r) => {
            fit.pass(r)?;
            None
        }
    };
    let Some(texts) = literals(values, style) else {
        return Ok(None);
    };
    if parts.is_some() && !one_begins_another(&texts) {
        return Ok(parts);
    }
    if texts.len() > BRANCHES_MAX {
        fit.outside(path, || {
            format!(
                "{} options that cannot be told apart by their first tokens are more than the \
                 {BRANCHES_MAX} this server follows at once",
                texts.len()
            )
        })?;
        return Ok(None);
    }
    let each = texts.into_iter().map(|t| vec![Part::Text(t)]).collect();
    Ok(Some(vec![Part::Any(each)]))
}

/// The texts that write `values`, each once: a string quoted and escaped, or raw
/// as `style` says, any other scalar as JSON. `None` where one is an array or an
/// object, or holds the `<` a raw value ends at.
fn literals(values: &[Value], style: Style) -> Option<Vec<String>> {
    let mut seen = HashSet::with_capacity(values.len());
    let mut texts = Vec::with_capacity(values.len());
    for v in values {
        let text = match v {
            Value::String(s) if style.is_json() => format!("\"{}\"", json_inner(s)),
            Value::String(s) if s.contains('<') => return None,
            Value::String(s) => s.clone(),
            Value::Array(_) | Value::Object(_) => return None,
            scalar => scalar.to_string(),
        };
        if seen.insert(text.clone()) {
            texts.push(text);
        }
    }
    Some(texts)
}

/// Whether one of `texts` is the beginning of another, a string's closing quote
/// aside.
fn one_begins_another(texts: &[String]) -> bool {
    let mut bodies: Vec<&str> = texts
        .iter()
        .map(|t| t.strip_suffix('"').unwrap_or(t))
        .collect();
    bodies.sort_unstable();
    // A text that begins others stands just before the first of them.
    bodies.windows(2).any(|w| w[1].starts_with(w[0]))
}

/// A value of the one type `ty` under the keywords of `o` that say what such a
/// value holds.
fn typed(
    o: &Map<String, Value>,
    ty: &str,
    style: Style,
    path: &str,
    fit: Fit<'_>,
) -> Result<Vec<Part>, Refusal> {
    match ty {
        "object" => {
            only(
                o,
                "type object",
                &["type", "properties", "required", "additionalProperties"],
                path,
                fit,
            )?;
            object(o, style.nested(), path, fit)
        }
        "string" => {
            only(o, "type string", &["type", "maxLength"], path, fit)?;
            let max = o.get("maxLength").map(|v| {
                valid::max_length(v).expect("valid::schema passed a maxLength that is a length")
            });
            Ok(match style {
                Style::Json | Style::JsonInMarkup(_) => vec![
                    Part::Text("\"".to_owned()),
                    Part::Free { max, style },
                    Part::Text("\"".to_owned()),
                ],
                Style::Raw(_) => vec![Part::Free { max, style }],
            })
        }
        "boolean" => {
            only(o, "type boolean", &["type"], path, fit)?;
            Ok(vec![Part::Pick(
                ["true", "false"]
                    .map(|t| Alt {
                        text: t.to_owned(),
                        then: Vec::new(),
                    })
                    .to_vec(),
            )])
        }
        "integer" | "number" => {
            only(o, &format!("type {ty}"), &["type"], path, fit)?;
            Ok(vec![Part::Num {
                integer: ty == "integer",
            }])
        }
        "null" => {
            only(o, "type null", &["type"], path, fit)?;
            Ok(vec![Part::Text("null".to_owned())])
        }
        "array" => {
            only(o, "type array", &["type", "items"], path, fit)?;
            let Some(items) = o.get("items") else {
                fit.outside(path, || "type array needs items, the schema of each item")?;
                return Ok(program::spaced_array(style.nested()));
            };
            let item = value(items, style.nested(), &format!("{path}.items"), fit)?;
            if !fit.widens() {
                return Ok(vec![Part::List { item }]);
            }
            // `items` says nothing, or not what every item is.
            let loose = says_nothing(items) || o.contains_key("prefixItems");
            Ok(if loose {
                program::spaced_array(style.nested())
            } else {
                program::spaced(["[", "]"], item)
            })
        }
        other => unreachable!("valid::schema passed {path}'s type \"{other}\""),
    }
}

/// Whether the schema `node` holds its value to nothing: a boolean one, or one
/// of annotations alone.
fn says_nothing(node: &Value) -> bool {
    node.as_object()
        .is_none_or(|o| o.keys().all(|k| ANNOTATIONS.contains(&k.as_str())))
}

/// One of the schemas a value may be of.
#[derive(Debug)]
pub(crate) struct Leaf<'v> {
    pub node: &'v Value,
    /// The one type of the node's list of them this is, `None` for the node as
    /// it stands.
    pub ty: Option<&'v str>,
    pub path: String,
}

impl Leaf<'_> {
    /// Whether its value is text ([`is_text`]).
    pub(crate) fn is_text(&self) -> bool {
        self.ty
            .map_or_else(|| is_text(self.node), |ty| ty == "string")
    }

    /// Whether its value is text and nothing else.
    pub(crate) fn is_text_alone(&self) -> bool {
        let all = |k| {
            let options = self.node.get(k).and_then(Value::as_array);
            options.is_none_or(|a| a.iter().all(Value::is_string))
        };
        self.is_text() && self.node.get("const").is_none_or(Value::is_string) && all("enum")
    }

    /// Whether its value is null alone.
    pub(crate) fn is_null(&self) -> bool {
        self.ty
            .or_else(|| self.node.get("type").and_then(Value::as_str))
            == Some("null")
    }

    /// Whether nothing of it says what its value is.
    pub(crate) fn is_any(&self) -> bool {
        let says = ["type", "const", "enum"];
        self.ty.is_none() && says.iter().all(|k| self.node.get(*k).is_none())
    }

    /// The parts that write one value of it ([`value`]).
    pub(crate) fn parts(&self, style: Style, fit: Fit<'_>) -> Result<Vec<Part>, Refusal> {
        match (self.ty, self.node) {
            (Some(ty), Value::Object(o)) => typed(o, ty, style, &self.path, fit),
            _ => value(self.node, style, &self.path, fit),
        }
    }
}

/// The schemas a value of `node` is of one of, one level down: an `anyOf`'s;
/// and, widened, one for each type of a list of them, and a `oneOf`'s, which is
/// read as an `anyOf`. `None` for a node read as it stands: widened, one `type`
/// says what the value is, and beside keywords that name an object's members a
/// branch would leave those out.
fn branches<'v>(node: &'v Value, path: &str, fit: Fit<'_>) -> Option<Vec<Leaf<'v>>> {
    let o = node.as_object()?;
    let of = |k: &str| {
        let alts = o
            .get(k)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())?;
        let leaf = |(i, node)| Leaf {
            node,
            ty: None,
            path: format!("{path}.{k}[{i}]"),
        };
        Some(alts.iter().enumerate().map(leaf).collect::<Vec<_>>())
    };
    if !fit.widens() {
        return of("anyOf");
    }
    match o.get("type") {
        Some(Value::Array(list)) => {
            let types: HashSet<&str> = list.iter().filter_map(Value::as_str).collect();
            let mut one = Vec::with_capacity(types.len());
            for ty in list.iter().filter_map(Value::as_str) {
                // An integer is a number too.
                let twice = one.iter().any(|l: &Leaf<'_>| l.ty == Some(ty));
                if !(twice || ty == "integer" && types.contains("number")) {
                    one.push(Leaf {
                        node,
                        ty: Some(ty),
                        path: path.to_owned(),
                    });
                }
            }
            Some(one)
        }
        Some(_) => None,
        None => {
            let k = ["anyOf", "oneOf"].into_iter().find(|k| of(k).is_some())?;
            let mut names = valid::SUPPLIES_PROPERTIES.iter().chain(&["properties"]);
            let left_out = names.any(|name| *name != k && o.contains_key(*name));
            if left_out { None } else { of(k) }
        }
    }
}

/// Every schema a value of `node` may be of, each read as it stands: `node`, or
/// what its branches ([`branches`]) give, however deep they go; and null beside
/// one that is [`nullable`].
pub(crate) fn leaves<'v>(node: &'v Value, path: String, fit: Fit<'_>, out: &mut Vec<Leaf<'v>>) {
    let literal = ["const", "enum"].iter().any(|k| node.get(k).is_some());
    match branches(node, &path, fit).filter(|_| !literal) {
        Some(all) => {
            for leaf in all {
                match leaf.ty {
                    Some(_) => out.push(leaf),
                    None => leaves(leaf.node, leaf.path, fit, out),
                }
            }
        }
        None => {
            let null = fit.widens() && node.as_object().is_some_and(nullable);
            let null = null.then(|| Leaf {
                node,
                ty: Some("null"),
                path: path.clone(),
            });
            out.push(Leaf {
                node,
                ty: None,
                path,
            });
            out.extend(null);
        }
    }
}

/// One of `all`, the branches of the node at `path`. Written raw, a text option
/// is outside the subset: a chat format reads a raw value as text or as JSON by
/// its schema, which would not say which; widened, the value is any text.
fn any_of(all: &[Leaf<'_>], style: Style, path: &str, fit: Fit<'_>) -> Result<Vec<Part>, Refusal> {
    let here = format!("{path}.anyOf");
    if all.len() > BRANCHES_MAX {
        fit.outside(&here, || {
            format!(
                "an anyOf of {} schemas is more than the {BRANCHES_MAX} this server serves in one",
                all.len()
            )
        })?;
        return Ok(any(style));
    }
    if matches!(style, Style::Raw(_)) && all.iter().any(Leaf::is_text) {
        fit.outside(&here, || {
            "an anyOf with a text option is not supported by this server in a chat format's \
             markup, which reads a value as text or as JSON by its schema"
        })?;
        return Ok(any(style));
    }
    let mut options = all
        .iter()
        .map(|leaf| leaf.parts(style, fit))
        .collect::<Result<Vec<_>, Refusal>>()?;
    Ok(if options.len() == 1 {
        options.remove(0)
    } else {
        vec![Part::Any(options)]
    })
}

/// A schema being written out ([`written_out`]).
struct Inliner<'a, 'b> {
    root: &'a Value,
    /// The path of the schema's root, which a refusal of its depth names.
    at: &'b str,
    /// The schemas the `$ref`s open on the way to this node point to,
    /// outermost first.
    open: Vec<&'a Value>,
    /// The schemas left of [`MAX_SCHEMAS`].
    left: usize,
    budget: &'b mut Budget,
    fit: Fit<'b>,
}

impl<'a> Inliner<'a, '_> {
    fn charge(&mut self, path: &str, n: usize) -> Result<(), Refusal> {
        let Some(left) = self.budget.bytes.checked_sub(n) else {
            // Nothing more of a widened schema is copied either: what does not
            // fit would be measured again at every `$ref` to it.
            self.left = 0;
            return Err(outside(
                path,
                format!("the schema passes {MAX_BODY} bytes once its $refs are written out"),
            ));
        };
        self.budget.bytes = left;
        Ok(())
    }

    fn too_deep(&self, why: &str) -> Refusal {
        outside(
            self.at,
            format!("the schema is too deeply nested once its $refs are written out ({why})"),
        )
    }

    /// `node` with every `$ref` in it replaced by the schema it points to, and
    /// the definitions dropped; `depth` is the arrays and objects around it in
    /// the text written so far. A `$ref` met again inside the schema it points
    /// to is a refusal (a recursive schema is not served), and so is a schema
    /// that writes out to more than [`MAX_SCHEMAS`] schemas, past the bytes
    /// left (each schema's path, key and value is charged before it is
    /// copied), or deeper than [`DEPTH_MAX`] allows, which is held before the
    /// walk goes down. Widened, a node refused so is `true`, any value, and the
    /// others stand.
    fn node(&mut self, node: &'a Value, path: &str, depth: usize) -> Result<Value, Refusal> {
        self.copied(node, path, depth).or_else(|r| {
            self.fit.pass(r)?;
            Ok(Value::Bool(true))
        })
    }

    /// [`Inliner::node`], its refusals as they are made.
    fn copied(&mut self, node: &'a Value, path: &str, depth: usize) -> Result<Value, Refusal> {
        self.left = self.left.checked_sub(1).ok_or_else(|| {
            outside(
                path,
                format!(
                    "the schema holds more than {MAX_SCHEMAS} schemas once its $refs are written out"
                ),
            )
        })?;
        self.budget.schemas = self.budget.schemas.checked_sub(1).ok_or_else(|| {
            outside(
                path,
                format!(
                    "the tools hold more than {WATCHED_SCHEMAS} schemas once their $refs are \
                     written out"
                ),
            )
        })?;
        self.charge(path, path.len())?;
        let Some(o) = node.as_object() else {
            self.charge(path, node.to_string().len())?;
            return Ok(node.clone());
        };
        if depth + 1 >= DEPTH_MAX {
            return Err(self.too_deep("the JSON parser reads 127 levels of arrays and objects"));
        }
        // The widened reading goes where `valid::schema` does not (a `oneOf`),
        // and reads no node that walk would refuse.
        if self.fit.widens()
            && let Err(r) = valid::one(node, path, self.root)
        {
            return Err(Refusal::outside_subset(r.message));
        }
        // The root of a tool's parameters is read for its own properties, as
        // the formats' scans read it, so a widened one keeps its `$ref`.
        let root = self.open.is_empty() && std::ptr::eq(node, self.root);
        if let Some(r) = o.get("$ref").filter(|_| !(root && self.fit.widens())) {
            return self.reference(o, r, path, depth);
        }
        let mut out = Map::new();
        for (k, v) in o {
            if DEFS.contains(&k.as_str()) {
                continue;
            }
            self.charge(path, k.len())?;
            let v = match (k.as_str(), v) {
                ("properties", Value::Object(p)) => {
                    let mut props = Map::new();
                    for (name, s) in p {
                        self.charge(path, name.len())?;
                        let here = format!("{path}.properties.{name}");
                        let s = self.node(s, &here, depth + 2)?;
                        props.insert(name.clone(), s);
                    }
                    Value::Object(props)
                }
                ("items", s) => self.node(s, &format!("{path}.items"), depth + 1)?,
                ("additionalProperties", s) if self.fit.widens() => {
                    self.node(s, &format!("{path}.additionalProperties"), depth + 1)?
                }
                ("anyOf" | "oneOf", Value::Array(a)) if k == "anyOf" || self.fit.widens() => {
                    let mut alts = Vec::with_capacity(a.len());
                    for (i, s) in a.iter().enumerate() {
                        alts.push(self.node(s, &format!("{path}.{k}[{i}]"), depth + 2)?);
                    }
                    Value::Array(alts)
                }
                _ => {
                    self.charge(path, v.to_string().len())?;
                    v.clone()
                }
            };
            out.insert(k.clone(), v);
        }
        Ok(Value::Object(out))
    }

    /// The schema the `$ref` `r` of the node `o` points to, written out.
    fn reference(
        &mut self,
        o: &Map<String, Value>,
        r: &Value,
        path: &str,
        depth: usize,
    ) -> Result<Value, Refusal> {
        let r = r
            .as_str()
            .expect("valid::schema passed a $ref that is a string");
        if let Some(k) = o.keys().find(|k| {
            let k = k.as_str();
            k != "$ref" && !ANNOTATIONS.contains(&k) && !DEFS.contains(&k)
        }) {
            self.fit.outside(path, || {
                format!("the keyword \"{k}\" beside $ref is not supported by this server")
            })?;
            // The target alone would leave out members these name.
            if o.contains_key("properties")
                || valid::SUPPLIES_PROPERTIES
                    .iter()
                    .any(|k| *k != "$ref" && o.contains_key(*k))
            {
                return Ok(Value::Bool(true));
            }
        }
        // Following a pointer reads the whole of it, each time it is met.
        self.charge(path, r.len())?;
        // A JSON pointer that names nothing here is a dangling reference,
        // which `valid` refused; an anchor or another document's URL is one
        // the compiler does not resolve.
        let target =
            valid::target(self.root, r).ok_or_else(|| outside(path, valid::no_target(r)))?;
        if self.open.iter().any(|t| std::ptr::eq(*t, target)) {
            return Err(outside(
                path,
                format!(
                    "$ref {r:?} is met again inside the schema it points to: a recursive \
                     schema is not supported by this server"
                ),
            ));
        }
        if self.open.len() == DEPTH_MAX {
            return Err(self.too_deep(&format!("more than {DEPTH_MAX} $refs lead to one schema")));
        }
        self.open.push(target);
        let out = self.node(target, path, depth);
        self.open.pop();
        out
    }
}

/// The objects around a watched call's arguments in the JSON its scan reads: the
/// schema of the arguments does not show the call's own.
const CALL_DEPTH: usize = 1;

/// `schema` with its `$ref`s written out ([`Inliner::node`]) within the
/// request's `budget`, refused when the JSON parser that
/// read the request could not read it back: a value nests no deeper than its
/// schema, so a call the program writes parses again. The walk holds the
/// nesting of the schemas themselves; the parse holds what an annotation or an
/// `enum` nests below one too, neither of which a widened reading writes.
fn written_out(
    schema: &Value,
    path: &str,
    budget: &mut Budget,
    fit: Fit<'_>,
) -> Result<Value, Refusal> {
    let mut inliner = Inliner {
        root: schema,
        at: path,
        open: Vec::new(),
        left: MAX_SCHEMAS,
        budget,
        fit,
    };
    if fit.widens() {
        return inliner.node(schema, path, CALL_DEPTH);
    }
    let out = inliner.node(schema, path, 0)?;
    serde_json::from_str(&out.to_string()).map_err(|e| inliner.too_deep(&e.to_string()))
}

/// Whether a string literal (`const` or `enum`) of `o` holds a `<`, which a
/// value written raw cannot: it ends at the text after it, and a `<` is how
/// that text begins.
fn raw_literal_holds_tag(o: &Map<String, Value>) -> bool {
    let literals = o.get("const").into_iter().chain(
        o.get("enum")
            .and_then(Value::as_array)
            .into_iter()
            .flatten(),
    );
    literals.filter_map(Value::as_str).any(|s| s.contains('<'))
}

/// A node's `type` against the kind of its values: `number` over integer
/// values is the compiler's to refuse (`valid` held every other kind to its
/// type).
fn agree(ty: Option<&str>, kind: &str, path: &str) -> Result<(), Refusal> {
    match ty {
        Some("number") if kind == "integer" => Err(outside(
            path,
            "type \"number\" over integer values is not supported by this server: write \
             \"integer\"",
        )),
        _ => Ok(()),
    }
}

/// One scalar written as parts: quoted when it is a JSON string.
fn spell(s: &Scalar, style: Style) -> Vec<Part> {
    let body = s.body(style);
    vec![Part::Text(if s.quoted(style) {
        format!("\"{body}\"")
    } else {
        body
    })]
}

/// The value of a `const`.
fn constant(c: &Value, ty: Option<&str>, style: Style, path: &str) -> Result<Vec<Part>, Refusal> {
    let s = Scalar::of(c, &format!("{path}.const"))?;
    agree(ty, s.kind(), path)?;
    Ok(spell(&s, style))
}

/// One of the `items` of an `enum`.
fn enumeration(
    items: &[Value],
    ty: Option<&str>,
    style: Style,
    path: &str,
) -> Result<Vec<Part>, Refusal> {
    let here = format!("{path}.enum");
    if items.len() > ENUM_MAX {
        return Err(outside(
            &here,
            format!(
                "an enum of {} options is more than the {ENUM_MAX} this server serves in one",
                items.len()
            ),
        ));
    }
    let values: Vec<Scalar> = items
        .iter()
        .map(|v| Scalar::of(v, &here))
        .collect::<Result<_, _>>()?;
    let kind = values[0].kind();
    if let Some(odd) = values.iter().find(|v| v.kind() != kind) {
        return Err(outside(
            &here,
            format!(
                "an enum of mixed kinds ({kind} and {}) is not supported by this server",
                odd.kind()
            ),
        ));
    }
    agree(ty, kind, path)?;
    let mut listed = HashSet::with_capacity(values.len());
    for v in &values {
        if !listed.insert(v) {
            return Err(outside(
                &here,
                format!("{:?} is listed twice", v.body(style)),
            ));
        }
        if v.body(style).is_empty() {
            return Err(outside(
                &here,
                "an empty string cannot be one of the options",
            ));
        }
    }
    if values.len() == 1 {
        return Ok(spell(&values[0], style));
    }
    let quoted = values[0].quoted(style);
    let pick = Part::Pick(
        values
            .iter()
            .map(|v| Alt {
                text: v.body(style),
                then: Vec::new(),
            })
            .collect(),
    );
    Ok(if quoted {
        vec![
            Part::Text("\"".to_owned()),
            pick,
            Part::Text("\"".to_owned()),
        ]
    } else {
        vec![pick]
    })
}

/// The names `o`'s `required` lists.
fn required<'v>(o: &'v Map<String, Value>, path: &str) -> Vec<&'v str> {
    match o.get("required") {
        None | Some(Value::Null) => Vec::new(),
        // `valid` held the names to strings.
        Some(Value::Array(names)) => names
            .iter()
            .map(|n| {
                n.as_str()
                    .expect("valid::schema passed a required name that is a string")
            })
            .collect(),
        Some(v) => unreachable!("valid::schema passed {path}'s required {v}"),
    }
}

/// `o`'s `properties`. One of null reads as absent, as some tool-schema
/// generators write an empty one, and so does such a `required`.
fn properties<'v>(o: &'v Map<String, Value>, path: &str) -> Option<&'v Map<String, Value>> {
    match o.get("properties") {
        None | Some(Value::Null) => None,
        Some(Value::Object(p)) => Some(p),
        Some(v) => unreachable!("valid::schema passed {path}'s properties {v}"),
    }
}

/// The schema of a member an object does not describe.
static ANY: Value = Value::Bool(true);

/// The schema of the members the object `o` may hold beside its `properties`,
/// for a widened reading: its `additionalProperties`, or any where it gives none
/// or another keyword may name some. `None` where it says it holds none.
fn others(o: &Map<String, Value>) -> Option<&Value> {
    let gives = |k: &&str| o.get(*k).is_some_and(|v| *v != Value::Bool(false));
    let mut rest = valid::SUPPLIES_PROPERTIES.into_iter();
    if rest.any(|k| k != "additionalProperties" && gives(&k)) {
        return Some(&ANY);
    }
    let unless_said = || o.get("unevaluatedProperties").is_none().then_some(&ANY);
    match o.get("additionalProperties") {
        Some(Value::Bool(false)) => None,
        Some(schema) => Some(schema),
        None => unless_said(),
    }
}

/// The schema of an argument a call may write beside those the `properties` of a
/// tool's `parameters` name, as JSON Schema reads them: one that holds it to nothing
/// where they say nothing of it, and `None` where they say there is none.
pub(crate) fn other_arguments(parameters: &Value) -> Option<&Value> {
    parameters.as_object().map_or(Some(&ANY), others)
}

/// An object written as JSON, its strings in the style `inner`: every property,
/// in the schema's order; or, widened, in any order, with members of other names
/// where it may hold some ([`others`]).
fn object(
    o: &Map<String, Value>,
    inner: Style,
    path: &str,
    fit: Fit<'_>,
) -> Result<Vec<Part>, Refusal> {
    let props = properties(o, path);
    let mut required: HashSet<&str> = HashSet::new();
    let mut unnamed = Vec::new();
    // A required name another keyword supplies (`additionalProperties`,
    // `allOf`, …) is valid, and has no schema here to write it by.
    for name in self::required(o, path) {
        if props.is_some_and(|p| p.contains_key(name)) {
            required.insert(name);
        } else {
            fit.outside(path, || {
                format!("required property {name:?} has no schema in properties")
            })?;
            unnamed.push(name);
        }
    }
    // An object that requires none of its properties is held to fewer
    // ([`any_start`]).
    let optional = props.map_or(0, Map::len) - required.len();
    if optional > BRANCHES_MAX && !required.is_empty() && !fit.widens() {
        return Err(outside(
            path,
            format!(
                "an object of {optional} optional properties is more than the {BRANCHES_MAX} \
                 this server serves in one"
            ),
        ));
    }
    let mut args: Vec<Arg<'_>> = props
        .into_iter()
        .flatten()
        .map(|(key, schema)| Arg {
            key,
            schema: Cow::Borrowed(schema),
            path: format!("{path}.properties.{key}"),
            required: required.contains(key.as_str()),
            takes: Takes::Json,
            tagged: true,
            fit,
        })
        .collect();
    if !fit.widens() {
        return object_of(&args, inner);
    }
    let others = others(o);
    args.extend(unnamed_args(unnamed, others, path, fit));
    spaced_object(&args, others, inner, path, fit)
}

/// The arguments `names`, which the object at `path` requires and gives no
/// schema of their own: each of the schema `others` it gives the members it does
/// not name. None where it says it holds no such member, which no object is
/// valid under.
fn unnamed_args<'a>(
    names: Vec<&'a str>,
    others: Option<&Value>,
    path: &str,
    fit: Fit<'a>,
) -> Vec<Arg<'a>> {
    let Some(schema) = others else {
        return Vec::new();
    };
    names
        .into_iter()
        .map(|key| Arg {
            key,
            schema: Cow::Owned(schema.clone()),
            path: format!("{path}.additionalProperties"),
            required: true,
            takes: Takes::Untyped,
            tagged: markable(key),
            fit,
        })
        .collect()
}

/// The most members one object of a watched call holds apart, each once: as many
/// as a walk may choose among at once, beside a name of none of them, the
/// object's end and that of a group of calls. One of more is any object.
const MEMBERS_MAX: usize = PLACES_MAX - 3;

/// A watched call's object whose properties are `args`, its strings in the
/// style `inner`: they come in any order, each at most once and every required
/// one before the end, with JSON's whitespace where the model writes some, and
/// beside them any number of members of other names, each of the schema `others`.
fn spaced_object(
    args: &[Arg<'_>],
    others: Option<&Value>,
    inner: Style,
    path: &str,
    fit: Fit<'_>,
) -> Result<Vec<Part>, Refusal> {
    if args.len() > MEMBERS_MAX {
        fit.outside(path, || {
            format!(
                "an object of {} properties is more than the {MEMBERS_MAX} this server holds \
                 in any order",
                args.len()
            )
        })?;
        return Ok(program::spaced_object(inner));
    }
    let text = |t: &str| Part::Text(t.to_owned());
    // A member: its name, up to the colon after it, then its value.
    let member = |mut parts: Vec<Part>, value: Vec<Part>| {
        parts.reserve_exact(value.len() + 2);
        parts.push(Part::Space);
        parts.extend(value);
        parts.push(Part::Space);
        parts
    };
    let members = args
        .iter()
        .map(|a| {
            let name = vec![text(&format!("\"{}\":", json_inner(a.key)))];
            Ok(Member {
                parts: member(name, value(&a.schema, inner, &a.path, fit)?),
                required: a.required,
            })
        })
        .collect::<Result<_, Refusal>>()?;
    let other = match others {
        None => None,
        Some(schema) => {
            let names = Arc::new(Names::beside(args.iter().map(|a| a.key), true));
            let name = vec![
                text("\""),
                Part::Name {
                    style: inner,
                    names,
                },
                text("\":"),
            ];
            let value = if says_nothing(schema) {
                any(inner)
            } else {
                value(schema, inner, &format!("{path}.additionalProperties"), fit)?
            };
            Some(member(name, value))
        }
    };
    let set = Set {
        members,
        other,
        sep: ",",
        none: "",
    };
    Ok(vec![
        text("{"),
        Part::Space,
        Part::Set(Arc::new(set)),
        text("}"),
    ])
}

/// An object whose properties are `args`, as JSON with its strings in the
/// style `inner`: the properties `required` names, in the schema's order,
/// each written, then the others in order, each of which may be left out —
/// a comma-led chain where any optional may be the first member written, as
/// llama.cpp's object rule builds it.
fn object_of(args: &[Arg<'_>], inner: Style) -> Result<Vec<Part>, Refusal> {
    /// One member: `sep`, the key, and the property's value.
    fn member(a: &Arg<'_>, sep: &str, inner: Style) -> Result<Vec<Part>, Refusal> {
        let mut parts = vec![Part::Text(format!("{sep}\"{}\": ", json_inner(a.key)))];
        parts.extend(value(&a.schema, inner, &a.path, a.fit)?);
        Ok(parts)
    }
    let close = Part::Text("}".to_owned());
    let optional: Vec<&Arg<'_>> = args.iter().filter(|a| !a.required).collect();
    let mut parts = vec![Part::Text("{".to_owned())];
    let mut written = false;
    for a in args.iter().filter(|a| a.required) {
        parts.extend(member(a, if written { ", " } else { "" }, inner)?);
        written = true;
    }
    if !written && !optional.is_empty() {
        // No property is required: any optional may be the object's first
        // member, which carries no comma of its own, and none at all is the
        // empty object.
        parts.push(any_start(
            &optional,
            &|a| member(a, "", inner),
            ", ",
            Vec::new(),
        )?);
        parts.push(close);
        return Ok(parts);
    }
    for a in &optional {
        parts.push(Part::Any(vec![Vec::new(), member(a, ", ", inner)?]));
    }
    parts.push(close);
    Ok(parts)
}

/// The order a chat format's template writes a call's arguments in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// As the call holds them: the object rule's order is the program's, the
    /// `required` ones in the schema's order, then the optional ones in
    /// order.
    Schema,
    /// By key, code point by code point, as a template that sorts them
    /// writes every call the model sees.
    Sorted,
}

/// One tool's parameters in a chat format's markup, `block` spelling one
/// parameter, a run that carries its own framing so any two are neighbours
/// apart. In [`Order::Schema`], the `required` ones, in the schema's order,
/// each written, then the optional ones in order, each of which may be left
/// out — the object rule ([`object_of`]); in [`Order::Sorted`], every
/// parameter in key order, each optional one left out or written in its
/// place. [`any_start`] takes over where no parameter is required and the
/// format writes something of its own for a call that writes none (a DSML
/// invoke's empty line).
pub(crate) fn object_parameters(
    args: &[Arg<'_>],
    order: Order,
    block: &impl Fn(&Arg<'_>) -> Result<Vec<Part>, Refusal>,
) -> Result<Vec<Part>, Refusal> {
    let mut parts = Vec::new();
    let mut each = |a: &Arg<'_>| -> Result<(), Refusal> {
        if a.required {
            parts.extend(block(a)?);
        } else {
            parts.push(Part::Any(vec![Vec::new(), block(a)?]));
        }
        Ok(())
    };
    match order {
        Order::Schema => {
            for a in args.iter().filter(|a| a.required) {
                each(a)?;
            }
            for a in args.iter().filter(|a| !a.required) {
                each(a)?;
            }
        }
        Order::Sorted => {
            let mut sorted: Vec<&Arg<'_>> = args.iter().collect();
            sorted.sort_by(|a, b| a.key.cmp(b.key));
            for a in sorted {
                each(a)?;
            }
        }
    }
    Ok(parts)
}

/// The optional `args` where any of them may be the first written: one
/// alternative per property, each written bare and followed by a fork per
/// later one — `sep` before it, a comma for a JSON member, nothing for a
/// markup block — with `none` first, what is written where every optional
/// is left out (the empty object; a DSML invoke's empty line). llama.cpp's
/// object rule builds this shape for an object no property of which is
/// required. Each property's bare parts are built once and shared
/// ([`Part::Run`]): the alternatives repeat them, and a schema costs its
/// size, not their product. The alternatives' forks grow as the square of the properties, so more of them
/// than [`MAX_SCHEMAS`] is outside the subset, refused before any is built.
pub(crate) fn any_start(
    args: &[&Arg<'_>],
    bare: &impl Fn(&Arg<'_>) -> Result<Vec<Part>, Refusal>,
    sep: &str,
    none: Vec<Part>,
) -> Result<Part, Refusal> {
    let n = args.len();
    let forks = n.saturating_mul(n.saturating_add(1)) / 2;
    if forks > MAX_SCHEMAS {
        return Err(outside(
            args.first().map_or("", |a| a.object()),
            format!(
                "{n} optional properties and none required: any may come first, which takes \
                 {forks} alternatives, more than the {MAX_SCHEMAS} schemas a request may write"
            ),
        ));
    }
    let members: Vec<Arc<[Part]>> = args
        .iter()
        .map(|a| bare(a).map(Arc::from))
        .collect::<Result<_, Refusal>>()?;
    let mut alts = vec![none];
    for i in 0..members.len() {
        let mut alt = vec![Part::Run(Arc::clone(&members[i]))];
        for member in &members[i + 1..] {
            let later = vec![Part::Text(sep.to_owned()), Part::Run(Arc::clone(member))];
            alt.push(Part::Any(vec![Vec::new(), later]));
        }
        alts.push(alt);
    }
    Ok(Part::Any(alts))
}

/// What the chat formats that write an argument outside JSON read its text as,
/// by the schema the request's own `properties` gives it, before any `$ref` is
/// written out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Takes {
    /// The schema admits a string ([`StringReads`](crate::qwenxml::StringReads)):
    /// text, whatever else it admits.
    Text,
    /// Its `type` is `boolean`.
    Boolean,
    /// Its `type` names other types: JSON.
    Json,
    /// It names no type. Qwen's scan reads JSON, the others JSON where the text
    /// parses as it, else text.
    Untyped,
}

/// One argument of a tool: its name and schema, its `$ref`s written out,
/// and whether the tool's `required` names it.
pub(crate) struct Arg<'a> {
    pub key: &'a str,
    pub schema: Cow<'a, Value>,
    pub path: String,
    pub required: bool,
    pub takes: Takes,
    /// Whether a chat format's markup can hold the name between its tags.
    pub tagged: bool,
    pub fit: Fit<'a>,
}

impl Arg<'_> {
    /// The path of the object it is a property of.
    fn object(&self) -> &str {
        self.path
            .strip_suffix(self.key)
            .and_then(|p| p.strip_suffix(".properties."))
            .unwrap_or(&self.path)
    }
}

/// A tool the request names.
pub(crate) struct Fun<'a> {
    pub name: &'a str,
    /// The path of its parameters.
    pub path: String,
    pub args: Vec<Arg<'a>>,
    /// The schema of the arguments a call may write beside `args`, unless the
    /// parameters say it writes none. A widened reading's alone.
    pub others: Option<Cow<'a, Value>>,
    /// Its arguments, written as JSON, are any object ([`Fun::loosened`]).
    pub loose: bool,
    pub fit: Fit<'a>,
}

impl Fun<'_> {
    /// The arguments as one JSON object, its strings in `style`: the tags of
    /// the call's markup its scan cuts the arguments at
    /// ([`Style::JsonInMarkup`]), or none where the scan ends them by the JSON
    /// itself ([`Style::Json`]).
    pub(crate) fn object(&self, style: Style) -> Result<Vec<Part>, Refusal> {
        if self.loose {
            return Ok(program::spaced_object(style));
        }
        if !self.fit.widens() {
            return object_of(&self.args, style);
        }
        let others = self.others.as_deref();
        spaced_object(&self.args, others, style, &self.path, self.fit)
    }

    /// The arguments in a chat format's markup, `block` spelling one parameter
    /// and carrying its own framing, and `close`, the text that ends them: as the
    /// object rule writes them ([`object_parameters`]); or, widened, in any
    /// order, each at most once and every required one before the close, and
    /// beside them, where the call may write some, any number of `other`, given
    /// the name and the argument whose value it writes. `none` is what the format
    /// writes for a call that writes none. An argument whose name the markup cannot
    /// hold is refused, loosened or not: the model writes that name and the scan
    /// reads it, so a program without it would shut out a call the tool takes.
    pub(crate) fn parameters(
        &self,
        order: Order,
        none: &'static str,
        close: &str,
        block: &impl Fn(&Arg<'_>) -> Result<Vec<Part>, Refusal>,
        other: &impl Fn(Undeclared<'_>) -> Result<Vec<Part>, Refusal>,
    ) -> Result<Vec<Part>, Refusal> {
        let text = |t: &str| Part::Text(t.to_owned());
        if !self.fit.widens() {
            let mut parts = object_parameters(&self.args, order, block)?;
            parts.push(text(close));
            return Ok(parts);
        }
        if let Some(a) = self.args.iter().find(|a| !a.tagged) {
            return Err(outside(&a.path, not_markable("the parameter name", a.key)));
        }
        let members = self.args.iter().map(|a| {
            Ok(Member {
                parts: block(a)?,
                required: a.required,
            })
        });
        let other = self.others.as_ref().map(|schema| {
            other(Undeclared {
                names: Arc::new(Names::beside(self.args.iter().map(|a| a.key), false)),
                value: Arg {
                    key: "",
                    schema: Cow::Borrowed(schema),
                    path: format!("{}.additionalProperties", self.path),
                    required: false,
                    takes: Takes::Untyped,
                    tagged: true,
                    fit: self.fit,
                },
            })
        });
        let set = Set {
            members: members.collect::<Result<_, Refusal>>()?,
            other: other.transpose()?,
            sep: "",
            none,
        };
        Ok(vec![Part::Set(Arc::new(set)), text(close)])
    }

    /// The tool as the loosest program that still holds the call's markup writes
    /// it: its arguments any JSON object, or, in a format that writes each in
    /// markup of its own, each of them left out or held to its one `type`, and
    /// others where it took some. A tool of more arguments than a walk may choose
    /// among is held to none of them, their names still each written once; it keeps
    /// those no markup can hold, which [`Fun::parameters`] refuses.
    fn loosened(mut self) -> Self {
        if self.args.len() > MEMBERS_MAX {
            self.args.retain(|a| !a.tagged);
            return Fun {
                others: Some(Cow::Borrowed(&ANY)),
                loose: true,
                ..self
            };
        }
        let args = self.args.into_iter().map(|a| Arg {
            schema: Cow::Owned(match a.schema.get("type") {
                Some(ty @ Value::String(_)) => json!({ "type": ty }),
                _ => ANY.clone(),
            }),
            required: false,
            ..a
        });
        Fun {
            args: args.collect(),
            others: self.others.map(|_| Cow::Borrowed(&ANY)),
            loose: true,
            ..self
        }
    }
}

/// An argument a tool does not name, as [`Fun::parameters`] has a chat format
/// spell it.
pub(crate) struct Undeclared<'a> {
    names: Arc<Names>,
    /// Its value's schema, under no name.
    pub value: Arg<'a>,
}

impl Undeclared<'_> {
    /// Whether its value may be any.
    pub(crate) fn is_any(&self) -> bool {
        says_nothing(&self.value.schema)
    }

    /// Its name, up to the tag it ends at.
    pub(crate) fn name(&self, ends: Ends) -> Part {
        Part::Name {
            style: Style::Raw(ends),
            names: Arc::clone(&self.names),
        }
    }
}

/// The tags a reply the request's tool-call scan reads keeps clear of: any
/// `<`, which begins the openers of the tag-framed formats. A JSON string
/// there writes one as `\u003c`.
const SCANNED: Ends = Ends {
    close: "<",
    never: &[],
};

/// What a call's parts are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallMode {
    /// A forced choice: the program writes the call from its opener on.
    Forced,
    /// `tool_choice: auto`: the model wrote the opener itself and the
    /// program follows from there.
    Watched,
}

/// A tool call in a format's markup, the opener apart from the rest.
pub(crate) struct Call {
    /// The text that opens a call and tells it from the free text around it:
    /// `None` where the markup has none to watch for.
    pub opener: Option<&'static str>,
    /// The call as parts, from the opener on when forced, after it when
    /// watched.
    pub parts: Vec<Part>,
}

impl Call {
    /// A call `opener` opens, `body` its parts after it.
    pub(crate) fn opened(opener: &'static str, mode: CallMode, body: Vec<Part>) -> Call {
        let lead = (mode == CallMode::Forced).then(|| Part::Text(opener.to_owned()));
        Call {
            opener: Some(opener),
            parts: lead.into_iter().chain(body).collect(),
        }
    }

    /// A call whose markup has no opener to watch for.
    pub(crate) fn unopened(parts: Vec<Part>) -> Call {
        Call {
            opener: None,
            parts,
        }
    }
}

/// A call as parts: `open`, then the function's name, then what `body` writes
/// after it. With several functions the name is a choice, each option followed
/// by its own function's body; with one it is forced. A forced call chooses
/// among the names' ids. A watched one follows the names' texts side by side: the
/// text after the opener in the piece that wrote it may enter the program inside
/// one ([`program::Walk::saw`]), and one tool's name may begin another's.
pub(crate) fn call(
    mode: CallMode,
    funs: &[Fun<'_>],
    open: &str,
    name: impl Fn(&str) -> String,
    body: impl Fn(&Fun<'_>) -> Result<Vec<Part>, Refusal>,
) -> Result<Vec<Part>, Refusal> {
    if let [f] = funs {
        let mut parts = vec![Part::Text(format!("{open}{}", name(f.name)))];
        parts.extend(body(f)?);
        return Ok(parts);
    }
    let choice = match mode {
        CallMode::Forced => Part::Pick(
            funs.iter()
                .map(|f| {
                    Ok(Alt {
                        text: name(f.name),
                        then: body(f)?,
                    })
                })
                .collect::<Result<_, Refusal>>()?,
        ),
        CallMode::Watched => Part::Any(
            funs.iter()
                .map(|f| {
                    let mut parts = vec![Part::Text(name(f.name))];
                    parts.extend(body(f)?);
                    Ok(parts)
                })
                .collect::<Result<_, Refusal>>()?,
        ),
    };
    let lead = (!open.is_empty()).then(|| Part::Text(open.to_owned()));
    Ok(lead.into_iter().chain([choice]).collect())
}

/// The calls of a watched group: `first`, then one call after another, `again`
/// before each past the first, until the model writes `close`. A call is one of
/// `funs`, `name` spelling its function's name and `body` what follows it. The
/// functions are held once, wherever a call stands in the group.
pub(crate) fn grouped(
    funs: &[Fun<'_>],
    [first, again, close]: [&str; 3],
    name: impl Fn(&str) -> String,
    body: impl Fn(&Fun<'_>) -> Result<Vec<Part>, Refusal>,
) -> Result<Vec<Part>, Refusal> {
    let text = |t: &str| Part::Text(t.to_owned());
    let one = Part::Run(call(CallMode::Watched, funs, "", name, body)?.into());
    Ok(vec![
        text(first),
        one.clone(),
        Part::Rep {
            close: vec![text(close)],
            more: vec![text(again), one],
        },
    ])
}

/// Whether `name` may name a function or an argument: text a chat format can
/// write between its tags without escaping.
fn plain(name: &str) -> bool {
    markable(name) && !name.contains('\\')
}

/// Whether a call's markup may hold `name` as it is and be read back.
fn markable(name: &str) -> bool {
    !name.is_empty() && !name.contains(|c: char| c.is_control() || "\"<>".contains(c))
}

/// The refusal of a name that is not [`markable`].
fn not_markable(what: &str, name: &str) -> String {
    format!(
        "{what} {name:?} cannot stand in the chat format's markup (non-empty, none of \" < > or a \
         control character)"
    )
}

/// The refusal of a name that is not [`plain`].
fn not_plain(what: &str, name: &str) -> String {
    format!(
        "{what} {name:?} is not a plain name (non-empty, none of \" \\ < > or a control character)"
    )
}

/// The tools of a request, with their arguments in the schema's order. Every
/// tool's schema is held valid ([`valid::tools`]) before the first is
/// compiled, so an invalid one is refused whatever the tools before it are,
/// and what this refuses is outside the subset: widened, the tools' names
/// alone, which a call cannot be held without.
fn funs<'a>(tools: &'a Value, fit: Fit<'a>) -> Result<Vec<Fun<'a>>, Refusal> {
    let listed = valid::tools(tools)?;
    if listed.len() > BRANCHES_MAX {
        return Err(outside(
            "tools",
            format!(
                "{} tools are more than the {BRANCHES_MAX} a call this server constrains may \
                 choose among",
                listed.len()
            ),
        ));
    }
    let mut out: Vec<Fun<'a>> = Vec::with_capacity(listed.len());
    let mut names: HashSet<&str> = HashSet::with_capacity(listed.len());
    // One budget for every tool's written-out parameters.
    let mut budget = Budget::new(fit);
    for tool in listed {
        if !plain(tool.name) {
            return Err(outside(&tool.path, not_plain("the tool name", tool.name)));
        }
        if !names.insert(tool.name) {
            let twice = format!("the tool {} is listed twice", tool.name);
            return Err(outside(&tool.path, twice));
        }
        out.push(fun(&tool, &mut budget, fit)?);
    }
    Ok(out)
}

/// The tool `tool`, its parameters written out within `budget`.
fn fun<'a>(tool: &valid::Tool<'a>, budget: &mut Budget, fit: Fit<'a>) -> Result<Fun<'a>, Refusal> {
    let here = &tool.here;
    let mut fun = Fun {
        name: tool.name,
        path: here.clone(),
        args: Vec::new(),
        others: None,
        loose: false,
        fit,
    };
    let Some((parameters, p)) = tool.parameters.and_then(|v| Some((v, v.as_object()?))) else {
        return Ok(fun);
    };
    // A call's markup writes the arguments as one object's properties, which a
    // root anyOf or $ref would not say.
    if let Some(k) = ["anyOf", "$ref"].into_iter().find(|k| p.contains_key(*k)) {
        fit.outside(here, || {
            format!(
                "the keyword \"{k}\" is not supported by this server at the root of a tool's \
                 parameters, which are one object's properties"
            )
        })?;
    }
    if let Some(t) = p.get("type").filter(|t| t.as_str() != Some("object")) {
        assert!(
            valid::type_list(t),
            "valid::tools passed {here}'s type {t}, neither \"object\" nor a list of types"
        );
        fit.outside(here, || valid::parameters_type(t))?;
    }
    let mut root = written_out(parameters, here, budget, fit)?;
    // Widened, a root too large to write out is any value: nothing but the
    // parameters' names is left of it.
    if let Some(r) = root.as_object_mut() {
        r.insert("type".to_owned(), Value::String("object".to_owned()));
    }
    // The schema compiler reads the whole object, so a keyword the subset does
    // not read is a refusal here, or noted, and never ignored.
    if !fit.noted() {
        value(&root, Style::Json, here, fit)?;
    }
    let required: HashSet<&str> = required(p, here).into_iter().collect();
    let named = properties(p, here);
    // `written_out` keeps every property, in order.
    let mut written = match root.get_mut("properties") {
        Some(Value::Object(w)) => std::mem::take(w).into_iter(),
        _ => Map::new().into_iter(),
    };
    for ((key, schema), text) in named.into_iter().flatten().zip(&tool.text) {
        let written = written.next().map_or_else(|| ANY.clone(), |(_, s)| s);
        if !plain(key) {
            fit.outside(here, || not_plain("the parameter name", key))?;
        }
        let takes = match schema.get("type") {
            _ if *text => Takes::Text,
            None => Takes::Untyped,
            Some(ty) if ty == "boolean" => Takes::Boolean,
            Some(_) => Takes::Json,
        };
        fun.args.push(Arg {
            key,
            schema: Cow::Owned(written),
            path: format!("{here}.properties.{key}"),
            required: required.contains(key.as_str()),
            takes,
            tagged: markable(key),
            fit,
        });
    }
    if fit.widens() {
        let others = root.as_object().map_or(Some(&ANY), others);
        let unnamed = self::required(p, here)
            .into_iter()
            .filter(|name| !named.is_some_and(|n| n.contains_key(*name)));
        fun.args
            .extend(unnamed_args(unnamed.collect(), others, here, fit));
        fun.others = others.map(|schema| Cow::Owned(schema.clone()));
    }
    Ok(fun)
}

/// What a request's `tool_choice` forces.
enum Forces<'a> {
    Any,
    Named(&'a str),
}

fn tool_choice(o: &Map<String, Value>) -> Result<Option<Forces<'_>>, Refusal> {
    let Some(c) = o.get("tool_choice").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    match c {
        Value::String(s) => match s.as_str() {
            "none" | "auto" => Ok(None),
            "required" => Ok(Some(Forces::Any)),
            other => Err(refuse(
                "tool_choice",
                format!(
                    "\"{other}\" is not supported by this server (none, auto, required or a named function)"
                ),
            )),
        },
        Value::Object(f) => {
            let named = f
                .get("function")
                .and_then(|g| g.get("name"))
                .or_else(|| f.get("name"))
                .and_then(Value::as_str);
            match (f.get("type").and_then(Value::as_str), named) {
                (Some("function"), Some(n)) => Ok(Some(Forces::Named(n))),
                _ => Err(refuse(
                    "tool_choice",
                    format!(
                        "{c} is not supported by this server (a named function is {{\"type\": \"function\", \"function\": {{\"name\": ...}}}})"
                    ),
                )),
            }
        }
        other => Err(refuse(
            "tool_choice",
            format!("must be a string or an object, not {}", type_of(other)),
        )),
    }
}

/// `parts` as the program of a reply or a forced call, no wider than a walk may
/// be.
fn built(parts: &[Part], env: &Env<'_>) -> Result<program::Program, Refusal> {
    program::held(parts, env)?;
    program::compile(parts, env)
}

/// The program of a forced tool call, written in the chat format's markup. A
/// refusal of it names the parameters of the tool whose own call is refused, the
/// first such, or the tools where only all of them together are.
fn tool_program(
    o: &Map<String, Value>,
    forces: &Forces<'_>,
    ask: &Ask<'_>,
    env: &Env<'_>,
) -> Result<program::Program, Refusal> {
    let tools = o
        .get("tools")
        .filter(|v| !v.is_null())
        .ok_or_else(|| refuse("tool_choice", "forcing a call needs the request's tools"))?;
    let mut funs = funs(tools, Fit::Exact)?;
    if let Forces::Named(n) = forces {
        funs.retain(|f| f.name == *n);
        if funs.is_empty() {
            return Err(refuse(
                "tool_choice",
                format!("the function {n} is not among the request's tools"),
            ));
        }
    }
    let parts = ask.format.call_parts(&funs, CallMode::Forced)?.parts;
    built(&parts, env).map_err(|r| {
        // Each tool's own call is built once more, up to the bytes one request
        // may compile.
        let mut left = program::COMPILE_BYTES;
        let refused = funs.iter().find(|&f| {
            if left == 0 {
                return false;
            }
            let env = Env::new(ask.tok, ask.vocab);
            let alone = ask
                .format
                .call_parts(std::slice::from_ref(f), CallMode::Forced)
                .and_then(|call| built(&call.parts, &env));
            left = left.saturating_sub(env.tokenised());
            alone.is_err()
        });
        let field = refused
            .and_then(|f| f.args.first())
            .map_or("tools", Arg::object);
        Refusal {
            field: Some(field.to_owned()),
            ..r
        }
    })
}

/// What `response_format` asks the reply to be.
enum Reply<'a> {
    Text,
    Schema(&'a Value),
    /// Any JSON object.
    Object,
}

/// `response_format`'s ask.
fn response_schema(o: &Map<String, Value>) -> Result<Reply<'_>, Refusal> {
    let Some(rf) = o.get("response_format").filter(|v| !v.is_null()) else {
        return Ok(Reply::Text);
    };
    match rf.get("type").and_then(Value::as_str) {
        Some("text") => Ok(Reply::Text),
        Some("json_object") => Ok(Reply::Object),
        Some("json_schema") => {
            let schema = rf
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .or_else(|| rf.get("schema"));
            match schema {
                Some(s @ Value::Object(_)) => Ok(Reply::Schema(s)),
                _ => Err(refuse(
                    "response_format",
                    "type json_schema needs json_schema.schema, an object",
                )),
            }
        }
        _ => Err(refuse(
            "response_format",
            format!("{rf} is not supported by this server (type text, json_object or json_schema)"),
        )),
    }
}

/// What a request's fields ask for ([`request`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct Asked {
    /// The program the output follows, `None` for free text.
    pub constraint: Option<Constraint>,
    /// Where a `tool_choice: auto` request's calls are not held to its tools'
    /// schemas, how far they are and why, naming the first tool and path the
    /// compiler does not serve. `None` where they are, and where the chat format
    /// has no call to watch for.
    pub unheld: Option<String>,
}

/// The constraint of a `tool_choice: auto` request with tools to scan for:
/// free text until the model opens a call — the format's own opener, then
/// the program a forced call compiles from there — and free text again past
/// the call's close, each further opener starting the program again.
///
/// The program holds every tool of the request. A tool whose schema is valid
/// but outside the subset is held to a wider one ([`Fit::Widened`]), which
/// admits every call the schema does; where the whole of that is more than a
/// program may be, a call is held to the tools' names and the format's markup,
/// its arguments any of their types ([`Fun::loosened`]). Only where that is
/// refused too, or a tool's name is one no call can be told by, does the request
/// run without a watch. [`Asked::unheld`] says which.
///
/// A format no watch reads has none either (Muse Spark's recipient slot names
/// the answer's channels (`self`, `commentary`, `user`) as well as a tool, so no
/// opener of its own can start a call's program; markup nothing parses has
/// none). A tool whose schema is invalid is refused by name, as a forced choice
/// refuses it ([`Refusal::outside_subset`] tells the two apart), however many
/// tools or keywords outside the subset come before it: [`valid`] reads every
/// tool before the first is compiled.
pub(super) fn watch(tools: &Value, ask: &Ask<'_>) -> Result<Asked, Refusal> {
    let widened = Widened::default();
    let funs = funs(tools, Fit::Widened(&widened));
    // A call of no functions is the format's opener alone.
    let text = match ask.format.call_parts(&[], CallMode::Watched) {
        Ok(call) => call.opener,
        Err(r) if r.unsupported => None,
        Err(r) => return Err(r),
    };
    let Some(text) = text else {
        return funs.map(|_| Asked::default()).or_else(|r| {
            if r.outside_subset {
                Ok(Asked::default())
            } else {
                Err(r)
            }
        });
    };
    let program = |funs: &[Fun<'_>]| {
        let env = Env::watched(ask.tok, ask.vocab);
        let parts = ask.format.call_parts(funs, CallMode::Watched)?.parts;
        program::held(&parts, &env)?;
        let prog = program::compile_in(&parts, &env, true)?;
        Ok::<_, Refusal>((prog, env.rules()?))
    };
    // A refusal of the whole names no tool of its own.
    let why = |r: Refusal| match r.field {
        Some(_) => r.message,
        None => format!("tools: {}", r.message),
    };
    let unwatched = |r: Refusal| {
        if !r.outside_subset {
            return Err(r);
        }
        Ok(Asked {
            constraint: None,
            unheld: Some(format!(
                "its tool calls are not held to its tools' names or schemas: {}",
                why(r)
            )),
        })
    };
    let funs = match funs {
        Ok(funs) => funs,
        Err(r) => return unwatched(r),
    };
    let ((prog, rules), unheld) = match program(&funs) {
        Ok(built) => {
            let line = |first| {
                format!(
                    "its tool calls are held to a wider schema than its tools', first at {first}"
                )
            };
            (built, widened.first().map(line))
        }
        Err(r) if r.outside_subset => {
            let loosened: Vec<Fun<'_>> = funs.into_iter().map(Fun::loosened).collect();
            match program(&loosened) {
                Ok(built) => {
                    let line = format!(
                        "its tool calls are held to its tools' names and not to their schemas: {}",
                        why(r)
                    );
                    (built, Some(line))
                }
                Err(r) => return unwatched(r),
            }
        }
        Err(r) => return Err(r),
    };
    // The opener is watched for by the one special token the vocabulary
    // holds for it, where it holds one, as the format's own scan reads it.
    let special = match ask.tok.encode(text)[..] {
        [id] if ask.tok.is_special(id) => Some(id),
        _ => None,
    };
    // DSML's opener is several tokens, one of them special: it is read where that one wrote its text.
    let written = match ask.tok.encode(dsml::DSML)[..] {
        [id] if ask.tok.is_special(id) => dsml::written_opener(text).map(|w| (id, w)),
        _ => None,
    };
    let constraint = Constraint::waiting_for(
        Opener {
            text,
            special,
            written,
            prog: Arc::new(prog),
        },
        rules,
        ask.tok.encode(&format!("{}\n\n", ask.think.close)),
        Arc::clone(ask.vocab),
    );
    Ok(Asked {
        constraint: Some(constraint),
        unheld,
    })
}

/// What a request's reply is, by its `response_format` and `tool_choice`: the one reading of
/// them, for every caller that treats the three apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplyKind {
    /// A forced tool call: the program writes the call's own header and starts with the first
    /// generated id, or at the model's own close of its reasoning.
    Call,
    /// A JSON document (`response_format` of type `json_schema` or `json_object`): the program
    /// starts with the first generated id, where a no-thinking answer is written. The prompt
    /// decides whether a think span is open there; the program closes one only where the prompt
    /// left it open, never one the prompt closed.
    Document,
    /// Neither: free text, which a `tool_choice: auto` watch may end in a call.
    Free,
}

/// The [`ReplyKind`] a request's fields ask for. A forced call comes first (a request that asks
/// for both is refused where it runs, [`request`]). A field [`request`] refuses is read as asking
/// for neither; the refusal is made where the request runs.
pub(crate) fn reply_kind(o: &Map<String, Value>) -> ReplyKind {
    if matches!(tool_choice(o), Ok(Some(_))) {
        ReplyKind::Call
    } else if matches!(response_schema(o), Ok(Reply::Schema(_) | Reply::Object)) {
        ReplyKind::Document
    } else {
        ReplyKind::Free
    }
}

/// What a request's fields ask for: a constraint, or none, that of the tools of
/// a `tool_choice: auto` request from `watch` ([`watch`]). A tool call and a schema
/// together are refused: a request has one program.
pub(super) fn request(
    o: &Map<String, Value>,
    ask: &Ask<'_>,
    watch: impl FnOnce(&Value, &Ask<'_>) -> Result<Asked, Refusal>,
) -> Result<Asked, Refusal> {
    if o.get("json_schema").is_some_and(|v| !v.is_null()) {
        return Err(Refusal {
            field: Some("json_schema".to_owned()),
            ..Refusal::invalid(
                "json_schema is not supported by this server: send the schema as response_format \
                 {\"type\": \"json_schema\", \"json_schema\": {\"schema\": ...}}"
                    .to_owned(),
            )
        });
    }
    let reply = response_schema(o)?;
    let forces = tool_choice(o)?;
    let env = Env::new(ask.tok, ask.vocab);
    // The reply is read for a call's markup when the request has tools to
    // scan for, so its strings keep clear of a `<` then.
    let style = if parses_tools(o) {
        Style::JsonInMarkup(SCANNED)
    } else {
        Style::Json
    };
    // `tool_choice: auto` (or none given) with tools to scan for: the
    // program starts where the model opens a call itself. A request without
    // tools, a format no watch reads and a JSON `response_format` (which
    // keeps its own one program below) have none.
    // A JSON reply keeps its own program, so no watch reads the tools; they
    // are still held valid, as a watch or a forced choice holds them.
    if forces.is_none() && !matches!(reply, Reply::Text) && parses_tools(o) {
        valid::tools(o.get("tools").expect("parses_tools held a tools array"))?;
    }
    if forces.is_none() && matches!(reply, Reply::Text) && parses_tools(o) {
        let tools = o.get("tools").expect("parses_tools held a tools array");
        return watch(tools, ask);
    }
    let call = forces.is_some();
    let prog = match (reply, &forces) {
        (Reply::Text, None) => return Ok(Asked::default()),
        (Reply::Schema(_) | Reply::Object, Some(_)) => {
            return Err(refuse(
                "response_format",
                "a JSON response_format and a forced tool_choice together are not supported by \
                 this server: a request has one program",
            ));
        }
        (Reply::Schema(s), None) => {
            let path = "response_format.json_schema.schema";
            valid::schema(s, None, path)?;
            let fit = Fit::Exact;
            let mut budget = Budget::new(fit);
            let parts = value(&written_out(s, path, &mut budget, fit)?, style, path, fit)?;
            built(&parts, &env).map_err(|r| Refusal {
                field: Some(path.to_owned()),
                ..r
            })?
        }
        (Reply::Object, None) => program::json_object(style, &env).map_err(|r| Refusal {
            field: Some("response_format".to_owned()),
            ..r
        })?,
        (Reply::Text, Some(f)) => tool_program(o, f, ask, &env)?,
    };
    let c = Constraint::new(
        prog,
        env.rules()?,
        ask.tok.encode(&format!("{}\n\n", ask.think.close)),
        Arc::clone(ask.vocab),
    );
    Ok(Asked {
        constraint: Some(if call { c.following_reasoning() } else { c }),
        unheld: None,
    })
}

#[cfg(test)]
mod watched;
