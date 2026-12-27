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
//! A schema that contradicts itself or JSON Schema (a `type` that is no type,
//! a `required` naming nothing, a `$ref` that points nowhere, ...) is
//! refused apart from that, by [`valid`] and before any of this reads it: the
//! compiler refuses what is outside the subset, [`Refusal::outside_subset`],
//! and a node outside it never hides an invalid one.
//!
//! `response_format` `json_object` asks for any JSON object with at least one
//! member, written in the same style ([`program::json_object`]).
//!
//! The JSON text is compact with one space after `:` and `,`. A `<` in a JSON
//! string's text (a constant, an enum option, a property name) is written as
//! `\u003c`. A free JSON string takes JSON's escapes; inside a tool call's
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
use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{Map, Value};

use super::Refusal;
use super::limits::{BRANCHES_MAX, DEPTH_MAX, ENUM_MAX};
use super::program::{self, Alt, Constraint, Env, Opener, Part, Style};
use super::raw::Ends;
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

fn type_of(v: &Value) -> &'static str {
    ::embed::request::json_type(v)
}

/// The text a JSON string body spells `s` as: the escapes of its characters,
/// without the quotes, and a `<` as `\u003c`. `/v1/systemone` cuts each option of a
/// question with the same text, so one function owns it.
fn json_inner(s: &str) -> String {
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
fn only(o: &Map<String, Value>, kind: &str, allowed: &[&str], path: &str) -> Result<(), Refusal> {
    match o
        .keys()
        .find(|k| !allowed.contains(&k.as_str()) && !ANNOTATIONS.contains(&k.as_str()))
    {
        Some(k) => Err(outside(
            path,
            format!("the keyword \"{k}\" is not supported by this server beside {kind}"),
        )),
        None => Ok(()),
    }
}

/// `node` as the parts that write one value of it. `style` is how a string is
/// written: quoted and escaped (JSON, in a reply of its own or inside a chat
/// format's markup), or as the raw text a chat format's string argument holds.
/// The schema is one [`valid`] passed: this refuses only what is outside the
/// subset.
pub(crate) fn value(node: &Value, style: Style, path: &str) -> Result<Vec<Part>, Refusal> {
    let o = match node {
        Value::Object(o) => o,
        // `true` and `false` are schemas too, which the compiler does not read.
        Value::Bool(_) => {
            return Err(outside(
                path,
                "a boolean schema is not supported by this server: write an object",
            ));
        }
        other => unreachable!(
            "valid::schema passed {path}, a {} where a schema is an object or a boolean",
            type_of(other)
        ),
    };
    if let Some(k) = o
        .keys()
        .find(|k| !READ.contains(&k.as_str()) && !ANNOTATIONS.contains(&k.as_str()))
    {
        return Err(outside(
            path,
            format!(
                "the keyword \"{k}\" is not supported by this server (read: {}, and annotations)",
                READ.join(", ")
            ),
        ));
    }
    let ty = match o.get("type") {
        None => None,
        Some(Value::String(t)) => Some(t.as_str()),
        Some(v) if valid::type_list(v) => {
            return Err(outside(
                path,
                "a list of types is not supported by this server: write one type",
            ));
        }
        Some(v) => unreachable!("valid::schema passed {path}'s type {v}"),
    };
    if matches!(style, Style::Raw(_)) {
        raw_literals_hold_no_tag(o, path)?;
    }
    if let Some(c) = o.get("const") {
        only(o, "const", &["const", "type"], path)?;
        let s = Scalar::of(c, &format!("{path}.const"))?;
        agree(ty, s.kind(), path)?;
        return Ok(spell(&s, style));
    }
    if let Some(e) = o.get("enum") {
        only(o, "enum", &["enum", "type"], path)?;
        return enumeration(e, ty, style, path);
    }
    if let Some(a) = o.get("anyOf") {
        only(o, "anyOf", &["anyOf"], path)?;
        return any_of(a, style, path);
    }
    match ty {
        Some("object") => {
            only(
                o,
                "type object",
                &["type", "properties", "required", "additionalProperties"],
                path,
            )?;
            object(o, style.nested(), path)
        }
        Some("string") => {
            only(o, "type string", &["type", "maxLength"], path)?;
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
        Some("boolean") => {
            only(o, "type boolean", &["type"], path)?;
            Ok(vec![Part::Pick(
                ["true", "false"]
                    .map(|t| Alt {
                        text: t.to_owned(),
                        then: Vec::new(),
                    })
                    .to_vec(),
            )])
        }
        Some(t @ ("integer" | "number")) => {
            only(o, &format!("type {t}"), &["type"], path)?;
            Ok(vec![Part::Num {
                integer: t == "integer",
            }])
        }
        Some("null") => {
            only(o, "type null", &["type"], path)?;
            Ok(vec![Part::Text("null".to_owned())])
        }
        Some("array") => {
            only(o, "type array", &["type", "items"], path)?;
            let items = o
                .get("items")
                .ok_or_else(|| outside(path, "type array needs items, the schema of each item"))?;
            Ok(vec![Part::List {
                item: value(items, style.nested(), &format!("{path}.items"))?,
            }])
        }
        Some(other) => unreachable!("valid::schema passed {path}'s type \"{other}\""),
        None => Err(outside(
            path,
            "a schema needs a type, an enum or a const to be served",
        )),
    }
}

/// One of `alts`, the schemas of an `anyOf`. Written raw, a text option is a
/// refusal: a chat format reads a raw value as text or as JSON by its schema,
/// which would not say which.
fn any_of(alts: &Value, style: Style, path: &str) -> Result<Vec<Part>, Refusal> {
    let here = format!("{path}.anyOf");
    let list = alts
        .as_array()
        .filter(|a| !a.is_empty())
        .expect("valid::schema passed an anyOf that is a non-empty array");
    if list.len() > BRANCHES_MAX {
        return Err(outside(
            &here,
            format!(
                "an anyOf of {} schemas is more than the {BRANCHES_MAX} this server serves in one",
                list.len()
            ),
        ));
    }
    if matches!(style, Style::Raw(_)) && list.iter().any(is_text) {
        return Err(outside(
            &here,
            "an anyOf with a text option is not supported by this server in a chat format's \
             markup, which reads a value as text or as JSON by its schema",
        ));
    }
    let mut options = list
        .iter()
        .enumerate()
        .map(|(i, s)| value(s, style, &format!("{here}[{i}]")))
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
    /// The bytes left of the request's.
    bytes: &'b mut usize,
}

impl<'a> Inliner<'a, '_> {
    fn charge(&mut self, path: &str, n: usize) -> Result<(), Refusal> {
        *self.bytes = self.bytes.checked_sub(n).ok_or_else(|| {
            outside(
                path,
                format!("the schema passes {MAX_BODY} bytes once its $refs are written out"),
            )
        })?;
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
    /// walk goes down.
    fn node(&mut self, node: &'a Value, path: &str, depth: usize) -> Result<Value, Refusal> {
        self.left = self.left.checked_sub(1).ok_or_else(|| {
            outside(
                path,
                format!(
                    "the schema holds more than {MAX_SCHEMAS} schemas once its $refs are written out"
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
        if let Some(r) = o.get("$ref") {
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
                ("anyOf", Value::Array(a)) => {
                    let mut alts = Vec::with_capacity(a.len());
                    for (i, s) in a.iter().enumerate() {
                        alts.push(self.node(s, &format!("{path}.anyOf[{i}]"), depth + 2)?);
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
            return Err(outside(
                path,
                format!("the keyword \"{k}\" beside $ref is not supported by this server"),
            ));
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

/// `schema` with its `$ref`s written out ([`Inliner::node`]) within the
/// request's `bytes` left of [`MAX_BODY`], refused when the JSON parser that
/// read the request could not read it back: a value nests no deeper than its
/// schema, so a call the program writes parses again. The walk holds the
/// nesting of the schemas themselves; the parse holds what an annotation or an
/// `enum` nests below one too.
fn written_out(schema: &Value, path: &str, bytes: &mut usize) -> Result<Value, Refusal> {
    let mut inliner = Inliner {
        root: schema,
        at: path,
        open: Vec::new(),
        left: MAX_SCHEMAS,
        bytes,
    };
    let out = inliner.node(schema, path, 0)?;
    serde_json::from_str(&out.to_string()).map_err(|e| inliner.too_deep(&e.to_string()))
}

/// Refuses a string literal (`const` or `enum`) with a `<` where the value is
/// written raw: a raw value ends at the text after it, and a `<` is how that
/// text begins.
fn raw_literals_hold_no_tag(o: &Map<String, Value>, path: &str) -> Result<(), Refusal> {
    let literals = o.get("const").into_iter().chain(
        o.get("enum")
            .and_then(Value::as_array)
            .into_iter()
            .flatten(),
    );
    if literals.filter_map(Value::as_str).any(|s| s.contains('<')) {
        return Err(outside(
            path,
            "raw string literals cannot contain '<': the chat format reads the value up to its \
             closing tag",
        ));
    }
    Ok(())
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

fn enumeration(
    e: &Value,
    ty: Option<&str>,
    style: Style,
    path: &str,
) -> Result<Vec<Part>, Refusal> {
    let here = format!("{path}.enum");
    let items = e
        .as_array()
        .filter(|a| !a.is_empty())
        .expect("valid::schema passed an enum that is a non-empty array");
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

/// An object written as JSON: every property, in the schema's order, its
/// strings in the style `inner`. A `properties` or `required` of null reads
/// as absent, as some tool-schema generators write an empty one.
fn object(o: &Map<String, Value>, inner: Style, path: &str) -> Result<Vec<Part>, Refusal> {
    let props = match o.get("properties") {
        None | Some(Value::Null) => None,
        Some(Value::Object(p)) => Some(p),
        Some(v) => unreachable!("valid::schema passed {path}'s properties {v}"),
    };
    let names: Vec<&str> = match o.get("required") {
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
    };
    // A required name another keyword supplies (`additionalProperties`,
    // `allOf`, …) is valid, and has no schema here to write it by.
    for name in &names {
        if !props.is_some_and(|p| p.contains_key(*name)) {
            return Err(outside(
                path,
                format!("required property {name:?} has no schema in properties"),
            ));
        }
    }
    let required: HashSet<&str> = names.into_iter().collect();
    // An object that requires none of its properties is held to fewer
    // ([`any_start`]).
    let optional = props.map_or(0, Map::len) - required.len();
    if optional > BRANCHES_MAX && !required.is_empty() {
        return Err(outside(
            path,
            format!(
                "an object of {optional} optional properties is more than the {BRANCHES_MAX} \
                 this server serves in one"
            ),
        ));
    }
    let args: Vec<Arg<'_>> = props
        .into_iter()
        .flatten()
        .map(|(key, schema)| Arg {
            key,
            schema: Cow::Borrowed(schema),
            path: format!("{path}.properties.{key}"),
            required: required.contains(key.as_str()),
        })
        .collect();
    object_of(&args, inner)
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
        parts.extend(value(&a.schema, inner, &a.path)?);
        Ok(parts)
    }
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
    } else {
        for a in &optional {
            parts.push(Part::Any(vec![Vec::new(), member(a, ", ", inner)?]));
        }
    }
    parts.push(Part::Text("}".to_owned()));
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
/// size, not their product. The alternatives' forks grow as the square of
/// the properties, so more of them than [`MAX_SCHEMAS`] is outside the
/// subset, refused before any is built.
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

/// One argument of a tool: its name and schema, its `$ref`s written out,
/// and whether the tool's `required` names it.
pub(crate) struct Arg<'a> {
    pub key: &'a str,
    pub schema: Cow<'a, Value>,
    pub path: String,
    pub required: bool,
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
    pub args: Vec<Arg<'a>>,
}

impl Fun<'_> {
    /// The arguments as one JSON object, its strings in `style`: the tags of
    /// the call's markup its scan cuts the arguments at
    /// ([`Style::JsonInMarkup`]), or none where the scan ends them by the JSON
    /// itself ([`Style::Json`]).
    pub(crate) fn object(&self, style: Style) -> Result<Vec<Part>, Refusal> {
        object_of(&self.args, style)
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
/// by its own function's body; with one it is forced.
pub(crate) fn call(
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
    let alts = funs
        .iter()
        .map(|f| {
            Ok(Alt {
                text: name(f.name),
                then: body(f)?,
            })
        })
        .collect::<Result<Vec<_>, Refusal>>()?;
    let lead = (!open.is_empty()).then(|| Part::Text(open.to_owned()));
    Ok(lead.into_iter().chain([Part::Pick(alts)]).collect())
}

/// The name a function or an argument may have: text a chat format can write
/// between its tags without escaping.
fn plain_name(what: &str, name: &str, path: &str) -> Result<(), Refusal> {
    if name.is_empty() || name.contains(|c: char| c.is_control() || "\"\\<>".contains(c)) {
        return Err(outside(
            path,
            format!(
                "{what} {name:?} is not a plain name (non-empty, none of \" \\ < > or a control character)"
            ),
        ));
    }
    Ok(())
}

/// The tools of a request, with their arguments in the schema's order. Every
/// tool's schema is held valid ([`valid::tools`]) before the first is
/// compiled, so an invalid one is refused whatever the tools before it are,
/// and what this refuses is outside the subset.
fn funs<'a>(tools: &'a Value) -> Result<Vec<Fun<'a>>, Refusal> {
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
    let mut bytes = MAX_BODY;
    for valid::Tool {
        name,
        path,
        here,
        parameters,
    } in listed
    {
        plain_name("the tool name", name, &path)?;
        if !names.insert(name) {
            return Err(outside(&path, format!("the tool {name} is listed twice")));
        }
        let args = match parameters {
            None => Vec::new(),
            Some(p) => {
                // A call's markup writes the arguments as one object's
                // properties, which a root anyOf or $ref would not say.
                if let Some(k) = ["anyOf", "$ref"].into_iter().find(|k| p.contains_key(*k)) {
                    return Err(outside(
                        &here,
                        format!(
                            "the keyword \"{k}\" is not supported by this server at the root of \
                             a tool's parameters, which are one object's properties"
                        ),
                    ));
                }
                if let Some(t) = p.get("type").filter(|t| t.as_str() != Some("object")) {
                    assert!(
                        valid::type_list(t),
                        "valid::tools passed {here}'s type {t}, neither \"object\" nor a list of types"
                    );
                    return Err(outside(&here, valid::parameters_type(t)));
                }
                // The schema compiler reads the whole object, so a keyword the
                // subset does not read is a refusal here and never ignored.
                let mut root = written_out(&Value::Object(p.clone()), &here, &mut bytes)?;
                if let Some(r) = root.as_object_mut() {
                    r.entry("type")
                        .or_insert_with(|| Value::String("object".to_owned()));
                }
                value(&root, Style::Json, &here)?;
                let props = match root.get_mut("properties") {
                    Some(Value::Object(w)) => std::mem::take(w),
                    _ => Map::new(),
                };
                // `written_out` keeps every property, in order.
                let required: HashSet<&str> = p
                    .get("required")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                p.get("properties")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                    .zip(props)
                    .map(|((key, _), (_, schema))| {
                        plain_name("the parameter name", key, &here)?;
                        Ok(Arg {
                            key,
                            schema: Cow::Owned(schema),
                            path: format!("{here}.properties.{key}"),
                            required: required.contains(key.as_str()),
                        })
                    })
                    .collect::<Result<_, Refusal>>()?
            }
        };
        out.push(Fun { name, args });
    }
    Ok(out)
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

/// `parts` as a program, no wider than a walk may be.
fn built(parts: &[Part], env: &Env<'_>) -> Result<program::Program, Refusal> {
    program::held(parts)?;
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
    let mut funs = funs(tools)?;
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
            .map_or("tools", |a| a.object());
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

/// The constraint of a `tool_choice: auto` request with tools to scan for:
/// free text until the model opens a call — the format's own opener, then
/// the program a forced call compiles from there — and free text again past
/// the call's close, each further opener starting the program again.
/// `Ok(None)` where no watch serves the request: a format no watch reads
/// (Muse Spark's recipient slot names the answer's channels (`self`,
/// `commentary`, `user`) as well as a tool, so no opener of its own can
/// start a call's program; markup nothing parses has none either), and tools
/// whose schemas are valid but outside the subset the compiler serves —
/// `auto` constrains what it can serve and leaves the rest to the model. A
/// tool whose schema is invalid is refused by name, as a forced choice
/// refuses it ([`Refusal::outside_subset`] tells the two apart), however many
/// tools or keywords outside the subset come before it: [`valid`] reads every
/// tool before the first is compiled.
fn watch(
    o: &Map<String, Value>,
    ask: &Ask<'_>,
    env: &Env<'_>,
) -> Result<Option<Constraint>, Refusal> {
    let tools = o
        .get("tools")
        .expect("parses_tools held a non-empty tools array");
    let unwatched = |r: Refusal| {
        if r.outside_subset || r.unsupported {
            Ok(None)
        } else {
            Err(r)
        }
    };
    let funs = match funs(tools) {
        Ok(funs) => funs,
        Err(r) => return unwatched(r),
    };
    let call = match ask.format.call_parts(&funs, CallMode::Watched) {
        Ok(call) => call,
        Err(r) => return unwatched(r),
    };
    let Some(text) = call.opener else {
        return Ok(None);
    };
    // The text after the opener in the piece that wrote it enters the
    // program at any character of its first text ([`program::Walk::saw`]),
    // and only text enters there: a choice of names is a fork of the names'
    // texts, which that text can begin, not a choice of ids.
    let parts: Vec<Part> = call
        .parts
        .into_iter()
        .map(|part| match part {
            Part::Pick(alts) => Part::Any(
                alts.into_iter()
                    .map(|alt| {
                        let mut parts = vec![Part::Text(alt.text)];
                        parts.extend(alt.then);
                        parts
                    })
                    .collect(),
            ),
            part => part,
        })
        .collect();
    let prog = match program::held(&parts).and_then(|()| program::compile_in(&parts, env, true)) {
        Ok(prog) => prog,
        Err(r) => return unwatched(r),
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
    Ok(Some(Constraint::waiting_for(
        Opener {
            text,
            special,
            written,
            prog: Arc::new(prog),
        },
        ask.tok.encode(&format!("{}\n\n", ask.think.close)),
        Arc::clone(ask.vocab),
    )))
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

/// The constraint a request's fields ask for, `None` for a request that
/// asks for none. A tool call and a schema together are refused: a request
/// has one program.
pub(crate) fn request(
    o: &Map<String, Value>,
    ask: &Ask<'_>,
) -> Result<Option<Constraint>, Refusal> {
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
        return watch(o, ask, &env);
    }
    let call = forces.is_some();
    let (prog, rules) = match (reply, &forces) {
        (Reply::Text, None) => return Ok(None),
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
            let mut bytes = MAX_BODY;
            let parts = value(&written_out(s, path, &mut bytes)?, style, path)?;
            let prog = built(&parts, &env).map_err(|r| Refusal {
                field: Some(path.to_owned()),
                ..r
            })?;
            (prog, Vec::new())
        }
        (Reply::Object, None) => program::json_object(style, &env).map_err(|r| Refusal {
            field: Some("response_format".to_owned()),
            ..r
        })?,
        (Reply::Text, Some(f)) => (tool_program(o, f, ask, &env)?, Vec::new()),
    };
    let c = Constraint::new(
        prog,
        rules,
        ask.tok.encode(&format!("{}\n\n", ask.think.close)),
        Arc::clone(ask.vocab),
    );
    Ok(Some(if call { c.following_reasoning() } else { c }))
}
