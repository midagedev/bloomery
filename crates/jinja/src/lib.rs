//! A Jinja subset, enough for the chat templates GGUF files carry.
//!
//! Environment semantics are Hugging Face's (`trim_blocks`, `lstrip_blocks`, the
//! `loopcontrols` extension, `tojson` as `json.dumps` with its `ensure_ascii`,
//! `indent`, `separators` and `sort_keys`), with the lexer's newline rules
//! (`\r\n` and `\r` read as `\n`, one trailing newline dropped), and `-`
//! whitespace control, `set` (plain and `ns.attr`, expressions or block captures;
//! capture-local assignments stay inside the body), `namespace(...)` (a
//! mapping or pairs, then keywords), `for` with tuple unpacking, an `if`
//! filter and `loop.*`, `break`/`continue`, `if`/`elif`/`else`, `macro`
//! outside any `for` and macro (called by name with positional and keyword
//! arguments; an argument not given is its default, else undefined; the body
//! sees its arguments and the template's top-level names as they are at the
//! call, never the caller's loop names; the call's value is the body's output
//! as a string), the conditional expression, `and`/`or`/`not`/`in`,
//! comparisons (a tuple literal only as the right side of `in`/`not in`
//! and as the value of a `separators=` argument, where it reads as a list), `+`/`-`/`*`/`/`/`//`/`%`/`~` (Python's rounding of `//` and
//! `%`), subscripts (a string's by character; `x.0` is `x[0]`) and slices `[start:stop:step]`
//! (Python's rules), string literals with Python's escapes,
//! `.items()`/`.keys()`/`.values()`/`.get()`/`.strip()`/`.lstrip()`/
//! `.rstrip()`/`.split()`/`.startswith()`/`.endswith()`/`.format()` with Python's
//! arguments (`.format()`'s fields are `{}`, `{N}` and `{name}` with `!s`/`!r`; a format spec or an
//! attribute in a field is refused by name), filters `tojson`/`from_json`/`length`/`count`/`trim`/`string`/
//! `lower`/`upper`/`capitalize`/`default`/`items`/`safe`/`replace`/`list`/`int`/`float`/`sort`/`dictsort` (Python string
//! conversion, optional integer count, positional or keyword arguments) and `map(attribute=…)`/`unique`, tests `defined`/`undefined`/`none`/`true`/
//! `false`/`boolean`/`string`/`number`/`integer`/`float`/`mapping`/`sequence`/`iterable`, and
//! `raise_exception`/`range`/`dict`, a call's `**mapping` argument (each item a keyword argument),
//! and Hugging Face's `{% generation %}` block (it renders its body,
//! in a scope of its own). Whitespace is Python's `str.isspace`, and
//! `{{ value }}` is Python's `str()`: a list or dict as its `repr`, a float in
//! `repr`'s shortest form. Anything else is a parse or render error, never
//! silent output: an argument the callee does not take, a macro defined
//! inside a `for`, a macro or a capture, filters on a block-set target,
//! a macro body that names `varargs`, `kwargs` or
//! `caller`, a macro used as a value, an undefined value, a namespace or a
//! range inside a list or dict literal, `capitalize` on a first character
//! whose title case is not its upper case, a `\N{...}` escape, a division by
//! zero, an arithmetic result that is not a finite number.
//!
//! Values are `serde_json` values plus `Undefined`, ranges and mutable
//! namespaces. Object keys keep the order they were parsed or built in, as a
//! Python dict's (serde_json's `preserve_order`).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::Arc;

use serde_json::{Map, Value};

/// The prefix a template's own refusal (`raise_exception`) carries.
const REFUSAL: &str = "raise_exception: ";

/// A template that failed to parse or to render.
#[derive(Debug, thiserror::Error)]
#[error("chat template: {0}")]
pub struct TemplateError(pub String);

impl TemplateError {
    /// The message the template refused the request with, when the template
    /// refused the request itself (`raise_exception`): the client's request,
    /// not a fault of the template. `None` for every other error.
    #[must_use]
    pub fn refusal(&self) -> Option<&str> {
        self.0.strip_prefix(REFUSAL)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, TemplateError> {
    Err(TemplateError(msg.into()))
}

/// How `tojson` writes a float. The default is Python's, which is the HF environment's and jinja2's.
/// A template written for llama.cpp's own jinja runtime (the decision models' `systemone`
/// templates) is rendered the way that runtime renders it, which writes a float as a C++ `ostream`
/// does a double.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Floats {
    /// `float.__repr__`: the shortest digits that read back, `1250.0`.
    #[default]
    Python,
    /// The `ostream` default for a double, six significant digits (`%g`): `1250`, `0.1`,
    /// `1.23457e+06`.
    Cpp,
}

/// A parsed chat template.
pub struct ChatTemplate {
    source: String,
    body: Vec<Node>,
}

impl ChatTemplate {
    /// Parses `source`; every branch is parsed, executed or not.
    pub fn parse(source: &str) -> Result<Self, TemplateError> {
        // jinja2's lexer: every newline is `\n`, and one trailing newline is
        // not output (`keep_trailing_newline` off).
        let text = source.replace("\r\n", "\n").replace('\r', "\n");
        let (segs, starts) = segment(text.strip_suffix('\n').unwrap_or(&text))?;
        let mut p = NodeParser {
            segs,
            starts,
            at: 0,
            depth: 0,
            loops: 0,
            in_macro: false,
            captures: 0,
        };
        let (body, end) = p.block(&[])?;
        if let Some(tag) = end {
            return err(format!("unexpected {{% {tag} %}}"));
        }
        Ok(ChatTemplate {
            source: source.to_owned(),
            body,
        })
    }

    /// The template text as given.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Renders with `vars` as the global context, floats as Python writes them.
    pub fn render(&self, vars: &Map<String, Value>) -> Result<String, TemplateError> {
        self.render_with(vars, Floats::Python)
    }

    /// Renders with `vars` as the global context and `tojson` writing floats as `floats` says.
    pub fn render_with(
        &self,
        vars: &Map<String, Value>,
        floats: Floats,
    ) -> Result<String, TemplateError> {
        let globals: HashMap<String, V> = vars
            .iter()
            .map(|(k, v)| (k.clone(), V::from(v.clone())))
            .collect();
        let mut r = Renderer {
            frames: vec![globals],
            floor: 0,
            calls: 0,
            floats,
            out: String::new(),
        };
        r.nodes(&self.body)?;
        Ok(r.out)
    }
}

// ---------------------------------------------------------------- segments

#[derive(Debug)]
enum Seg {
    Text(String),
    Out(String),
    Stmt(String),
}

struct Piece {
    seg: Seg,
    /// Where the piece starts in the source.
    start: usize,
    /// A tag: `{%-`/`{{-` trims all whitespace before it.
    trim_left: bool,
    /// A block tag under `lstrip_blocks`: the whitespace back to the line start goes.
    lstrip: bool,
    /// `-%}`/`-}}` trims all whitespace after it.
    trim_right: bool,
    /// `+%}`/`+#}`: `trim_blocks` leaves the newline after it.
    keep_right: bool,
    /// `{% %}` or `{# #}` (`trim_blocks` applies).
    block: bool,
    is_tag: bool,
}

/// Splits the source into text and tags and applies whitespace control. Returns the segments and
/// the byte offset at which each starts.
fn segment(src: &str) -> Result<(Vec<Seg>, Vec<usize>), TemplateError> {
    let mut raw: Vec<Piece> = Vec::new();
    let text = |t: &str, start: usize| Piece {
        seg: Seg::Text(t.to_owned()),
        start,
        trim_left: false,
        lstrip: false,
        trim_right: false,
        keep_right: false,
        block: false,
        is_tag: false,
    };
    let b = src.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let open = [("{{", "}}"), ("{%", "%}"), ("{#", "#}")]
            .iter()
            .filter_map(|&(o, c)| src[i..].find(o).map(|at| (i + at, o, c)))
            .min_by_key(|t| t.0);
        let Some((at, o, c)) = open else {
            raw.push(text(&src[i..], i));
            break;
        };
        if at > i {
            raw.push(text(&src[i..at], i));
        }
        let mut j = at + 2;
        let trim_left = b.get(j) == Some(&b'-');
        let keep_left = b.get(j) == Some(&b'+');
        if trim_left || keep_left {
            j += 1;
        }
        let close = find_close(src, j, c)
            .ok_or_else(|| TemplateError(format!("unclosed {o} at byte {at}")))?;
        let block = o != "{{";
        let trim_right = close > j && b[close - 1] == b'-';
        let keep_right = block && close > j && b[close - 1] == b'+';
        let end = if trim_right || keep_right {
            close - 1
        } else {
            close
        };
        let inner = src[j..end].trim_matches(py_space).to_owned();
        let seg = match o {
            "{{" => Seg::Out(inner),
            "{%" => Seg::Stmt(inner),
            _ => Seg::Text(String::new()),
        };
        raw.push(Piece {
            seg,
            start: at,
            trim_left,
            lstrip: block && !keep_left,
            trim_right,
            keep_right,
            block,
            is_tag: true,
        });
        i = close + 2;
    }
    // The lexer is at a line start where the source begins and after a `{% %}` or `{# #}` whose
    // newline `trim_blocks` took; `lstrip_blocks` strips a text's last line there as after a `\n`.
    let mut line_start = true;
    for k in 0..raw.len() {
        if !raw[k].is_tag {
            continue;
        }
        let (tl, ls, tr, kr, block) = (
            raw[k].trim_left,
            raw[k].lstrip,
            raw[k].trim_right,
            raw[k].keep_right,
            raw[k].block,
        );
        if k > 0
            && !raw[k - 1].is_tag
            && let Seg::Text(t) = &mut raw[k - 1].seg
        {
            if tl {
                t.truncate(t.trim_end_matches(py_space).len());
            } else if ls {
                let line = t.rfind('\n').map_or(0, |at| at + 1);
                if (line > 0 || line_start) && t[line..].chars().all(py_space) {
                    t.truncate(line);
                }
            }
        }
        line_start = false;
        if k + 1 < raw.len()
            && !raw[k + 1].is_tag
            && let Seg::Text(t) = &mut raw[k + 1].seg
        {
            if tr {
                *t = t.trim_start_matches(py_space).to_owned();
            } else if block
                && !kr
                && let Some(rest) = t.strip_prefix('\n')
            {
                *t = rest.to_owned();
                line_start = true;
            }
        }
    }
    Ok(raw.into_iter().map(|p| (p.seg, p.start)).unzip())
}

/// Python's `str.isspace`: Rust's `White_Space` and the four separators
/// U+001C–U+001F, which Python counts and Rust does not.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The byte at which the tag whose body starts at `from` closes. A comment ends at the first `#}`; the
/// closer of an expression or a statement is the first outside a string.
fn find_close(src: &str, from: usize, close: &str) -> Option<usize> {
    if close == "#}" {
        return src[from..].find(close).map(|at| from + at);
    }
    let b = src.as_bytes();
    let mut i = from;
    let mut quote: Option<u8> = None;
    while i + 1 < b.len() {
        let c = b[i];
        match quote {
            Some(q) => {
                if c == b'\\' {
                    i += 1;
                } else if c == q {
                    quote = None;
                }
            }
            None => {
                if c == b'\'' || c == b'"' {
                    quote = Some(c);
                } else if b[i..].starts_with(close.as_bytes()) {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- AST

#[derive(Debug)]
enum Node {
    Text(String),
    Out(Expr),
    If(Vec<(Expr, Vec<Node>)>, Vec<Node>),
    For {
        targets: Vec<String>,
        iter: Expr,
        /// `for … in … if cond`: the items the loop runs over.
        filter: Option<Expr>,
        body: Vec<Node>,
        uses_loop: bool,
        uses_loop_neighbors: bool,
    },
    Set {
        name: String,
        attr: Option<String>,
        value: SetValue,
    },
    Macro(Arc<Macro>),
    /// `{% generation %}…{% endgeneration %}`: the body renders as itself, in a scope of its own.
    Generation(Vec<Node>),
    Break,
    Continue,
}

#[derive(Debug)]
enum SetValue {
    Expr(Expr),
    Capture(Vec<Node>),
}

/// A `{% macro name(params) %}` definition.
#[derive(Debug)]
struct Macro {
    name: String,
    /// Each parameter and its default.
    params: Vec<(String, Option<Expr>)>,
    body: Vec<Node>,
}

#[derive(Debug, Clone)]
enum Expr {
    Lit(Value),
    LitShared(Arc<Value>),
    Name(String),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    /// `obj[start:stop:step]`, each part optional.
    Slice(
        Box<Expr>,
        Option<Box<Expr>>,
        Option<Box<Expr>>,
        Option<Box<Expr>>,
    ),
    /// A call: the callee, the positional arguments, the keyword (`name = expr`) and the `**`
    /// mappings ([`NodeParser::args`]).
    Call(Box<Expr>, Vec<Expr>, Vec<(String, Expr)>, Vec<Expr>),
    Filter(Box<Expr>, String, Vec<Expr>, Vec<(String, Expr)>, Vec<Expr>),
    /// `x is [not] name [args]`: the value, the test, its arguments and the `not`.
    Test(Box<Expr>, String, Vec<Expr>, bool),
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Bin(Box<Expr>, BinOp, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
}

/// The arguments of a call, as [`NodeParser::args`] reads them.
#[derive(Default)]
struct CallArgs {
    args: Vec<Expr>,
    kwargs: Vec<(String, Expr)>,
    /// The `**` mappings.
    unpacks: Vec<Expr>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Concat,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
}

/// The deepest nesting the parser descends: template blocks, and apart from them one tag's
/// expression, each counting its outermost level. A template past it is an error, not a stack
/// overflow. 64 is 16x the deepest expression (4) and 6x the deepest blocks (11) of the repo's
/// templates, and 1/32 of the 2050 levels at which a release build overflows 8 MiB (4.1 KB a level).
const MAX_NESTING: usize = 64;

struct NodeParser {
    segs: Vec<Seg>,
    /// The byte offset in the source at which each segment starts.
    starts: Vec<usize>,
    at: usize,
    /// The [`NodeParser::block`] calls in progress.
    depth: usize,
    /// `for` bodies around the tag being parsed, counted inside the
    /// innermost macro body (a `break` there cannot leave the macro).
    loops: usize,
    /// Inside a macro body.
    in_macro: bool,
    /// Capture bodies around the tag; macros there need lexical closures.
    captures: usize,
}

impl NodeParser {
    /// Parses nodes until one of `ends` (a statement keyword) or the end. Every nesting of
    /// statements (`if`, `for`, `macro` bodies) descends through here, under [`MAX_NESTING`].
    fn block(&mut self, ends: &[&str]) -> Result<(Vec<Node>, Option<String>), TemplateError> {
        if self.depth == MAX_NESTING {
            let at = self.starts[self.at.saturating_sub(1)];
            return err(format!(
                "template nesting deeper than {MAX_NESTING} at byte {at}"
            ));
        }
        self.depth += 1;
        let r = self.nodes(ends);
        self.depth -= 1;
        r
    }

    fn nodes(&mut self, ends: &[&str]) -> Result<(Vec<Node>, Option<String>), TemplateError> {
        let mut nodes = Vec::new();
        while self.at < self.segs.len() {
            let seg = std::mem::replace(&mut self.segs[self.at], Seg::Text(String::new()));
            self.at += 1;
            match seg {
                Seg::Text(t) => {
                    if !t.is_empty() {
                        nodes.push(Node::Text(t));
                    }
                }
                Seg::Out(src) => nodes.push(Node::Out(parse_expr_all(&src)?)),
                Seg::Stmt(src) => {
                    let kw = src.split(py_space).next().unwrap_or("").to_owned();
                    if ends.contains(&kw.as_str()) {
                        // The caller reads the rest of the tag (elif's condition).
                        self.segs[self.at - 1] = Seg::Stmt(src);
                        return Ok((nodes, Some(kw)));
                    }
                    nodes.push(self.statement(&kw, &src)?);
                }
            }
        }
        Ok((nodes, None))
    }

    fn statement(&mut self, kw: &str, src: &str) -> Result<Node, TemplateError> {
        let rest = src[kw.len()..].trim_matches(py_space);
        match kw {
            "if" => self.if_chain(rest),
            "for" => {
                let mut t = Lexer::new(rest)?;
                let mut targets = vec![t.name()?];
                while t.eat_op(",") {
                    targets.push(t.name()?);
                }
                if !t.eat_name("in") {
                    return err(format!("for without `in`: {src}"));
                }
                // jinja2 reads the iterable without a conditional expression:
                // an `if` after it filters the items.
                let iter = t.or()?;
                let filter = if t.eat_name("if") {
                    Some(t.expr()?)
                } else {
                    None
                };
                t.end(src)?;
                self.loops += 1;
                let (body, end) = self.block(&["endfor"])?;
                self.loops -= 1;
                self.expect_end(end, "endfor", src)?;
                let (uses_loop, uses_loop_neighbors) = loop_usage(&body, &targets);
                Ok(Node::For {
                    targets,
                    iter,
                    filter,
                    body,
                    uses_loop,
                    uses_loop_neighbors,
                })
            }
            "set" => {
                let mut t = Lexer::new(rest)?;
                let name = t.name()?;
                let attr = if t.eat_op(".") { Some(t.name()?) } else { None };
                if attr.is_none()
                    && matches!(
                        name.as_str(),
                        "true" | "false" | "none" | "True" | "False" | "None"
                    )
                {
                    return err(format!("invalid set target {name}"));
                }
                let value = if t.eat_op("=") {
                    let value = t.expr()?;
                    t.end(src)?;
                    SetValue::Expr(value)
                } else {
                    if t.eat_op("|") {
                        return err(format!("filters on block set are not supported: {src}"));
                    }
                    t.end(src)?;
                    self.captures += 1;
                    let result = self.block(&["endset"]);
                    self.captures -= 1;
                    let (body, end) = result?;
                    if end.is_some()
                        && let Some(Seg::Stmt(end)) = self.segs.get(self.at.saturating_sub(1))
                        && end.trim_matches(py_space) != "endset"
                    {
                        return err(format!("endset takes nothing: {{% {end} %}}"));
                    }
                    self.expect_end(end, "endset", src)?;
                    SetValue::Capture(body)
                };
                Ok(Node::Set { name, attr, value })
            }
            "break" | "continue" => {
                if !rest.is_empty() {
                    return err(format!("{{% {kw} %}} takes nothing: {{% {src} %}}"));
                }
                if self.loops == 0 {
                    return err(format!("{{% {kw} %}} outside a for loop"));
                }
                Ok(if kw == "break" {
                    Node::Break
                } else {
                    Node::Continue
                })
            }
            "macro" => self.macro_def(rest, src),
            "generation" => {
                if !rest.is_empty() {
                    return err(format!("{{% generation %}} takes nothing: {{% {src} %}}"));
                }
                // The body is a call block's: a loop around the tag is not its loop.
                let outer = std::mem::replace(&mut self.loops, 0);
                let (body, end) = self.block(&["endgeneration"])?;
                self.loops = outer;
                self.expect_end(end, "endgeneration", src)?;
                Ok(Node::Generation(body))
            }
            _ => err(format!("unsupported tag {{% {src} %}}")),
        }
    }

    /// `{% macro name(a, b=default) %}…{% endmacro %}`.
    fn macro_def(&mut self, rest: &str, src: &str) -> Result<Node, TemplateError> {
        if self.captures > 0 {
            return err(format!(
                "{{% {src} %}}: a macro inside a block set capture is not supported"
            ));
        }
        if self.loops > 0 || self.in_macro {
            return err(format!(
                "{{% {src} %}}: a macro inside a for loop or a macro is not supported"
            ));
        }
        let mut t = Lexer::new(rest)?;
        let name = t.name()?;
        t.expect_op("(")?;
        let mut params: Vec<(String, Option<Expr>)> = Vec::new();
        while !t.eat_op(")") {
            let p = t.name()?;
            if params.iter().any(|(q, _)| *q == p) {
                return err(format!("{{% {src} %}}: parameter {p} given twice"));
            }
            let default = if t.eat_op("=") { Some(t.expr()?) } else { None };
            params.push((p, default));
            if !t.eat_op(",") {
                t.expect_op(")")?;
                break;
            }
        }
        t.end(src)?;
        self.in_macro = true;
        let (body, end) = self.block(&["endmacro"])?;
        self.in_macro = false;
        self.expect_end(end, "endmacro", src)?;
        Ok(Node::Macro(Arc::new(Macro { name, params, body })))
    }

    fn if_chain(&mut self, first_cond: &str) -> Result<Node, TemplateError> {
        let mut arms = Vec::new();
        let mut cond = parse_expr_all(first_cond)?;
        loop {
            let (body, end) = self.block(&["elif", "else", "endif"])?;
            arms.push((cond, body));
            let Some(end) = end else {
                return err("if without endif");
            };
            let Seg::Stmt(src) =
                std::mem::replace(&mut self.segs[self.at - 1], Seg::Text(String::new()))
            else {
                return err("internal: lost the closing tag");
            };
            match end.as_str() {
                "elif" => cond = parse_expr_all(src["elif".len()..].trim_matches(py_space))?,
                "else" => {
                    let (els, end) = self.block(&["endif"])?;
                    self.expect_end(end, "endif", &src)?;
                    return Ok(Node::If(arms, els));
                }
                _ => return Ok(Node::If(arms, Vec::new())),
            }
        }
    }

    fn expect_end(
        &mut self,
        end: Option<String>,
        want: &str,
        src: &str,
    ) -> Result<(), TemplateError> {
        if end.as_deref() != Some(want) {
            return err(format!("{src}: missing {{% {want} %}}"));
        }
        // Consume the end tag the block left in place.
        self.segs[self.at - 1] = Seg::Text(String::new());
        Ok(())
    }
}

fn parse_expr_all(src: &str) -> Result<Expr, TemplateError> {
    let mut t = Lexer::new(src)?;
    let e = t.expr()?;
    t.end(src)?;
    Ok(e)
}

// ---------------------------------------------------------------- expressions

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Name(String),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
}

const OPS: [&str; 24] = [
    "//", "==", "!=", "<=", ">=", "<", ">", "+", "-", "*", "/", "%", "~", "|", ".", ",", ":", "(",
    ")", "[", "]", "{", "}", "=",
];

struct Lexer {
    toks: Vec<Tok>,
    /// The byte offset in the source of each token, then the source's length.
    offs: Vec<usize>,
    at: usize,
    /// The next primary is the right side of `in`/`not in`, the one place a
    /// tuple literal is read (as a list).
    tuple_in: bool,
    /// The [`Lexer::nested`] steps in progress.
    depth: usize,
}

/// One escape of a string literal after its backslash (`cs[at]` onwards), as
/// jinja2 reads it: the literal's non-ASCII characters in Python's
/// `backslashreplace` form, then `unicode-escape`. Returns where the literal
/// goes on.
fn string_escape(cs: &[char], at: usize, s: &mut String) -> Result<usize, String> {
    let Some(&e) = cs.get(at) else {
        return Err("a dangling escape".into());
    };
    let hex = |n: usize, name: &str| -> Result<u32, String> {
        let digits: String = cs.get(at + 1..at + 1 + n).unwrap_or(&[]).iter().collect();
        if digits.len() != n || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!("truncated \\{name} escape"));
        }
        u32::from_str_radix(&digits, 16).map_err(|e| e.to_string())
    };
    let code = |u: u32| {
        char::from_u32(u).ok_or_else(|| {
            if (0xD800..0xE000).contains(&u) {
                format!("a surrogate escape U+{u:04X} (not a character)")
            } else {
                format!("an escape past U+10FFFF: {u:X}")
            }
        })
    };
    let simple = match e {
        '\n' => Some(None),
        '\\' | '\'' | '"' => Some(Some(e)),
        'a' => Some(Some('\u{7}')),
        'b' => Some(Some('\u{8}')),
        'f' => Some(Some('\u{c}')),
        'n' => Some(Some('\n')),
        'r' => Some(Some('\r')),
        't' => Some(Some('\t')),
        'v' => Some(Some('\u{b}')),
        _ => None,
    };
    if let Some(c) = simple {
        s.extend(c);
        return Ok(at + 1);
    }
    match e {
        '0'..='7' => {
            let n = cs[at..]
                .iter()
                .take(3)
                .take_while(|c| ('0'..='7').contains(*c))
                .count();
            let digits: String = cs[at..at + n].iter().collect();
            let u = u32::from_str_radix(&digits, 8).map_err(|e| e.to_string())?;
            s.push(code(u)?);
            Ok(at + n)
        }
        'x' => {
            s.push(code(hex(2, "x")?)?);
            Ok(at + 3)
        }
        'u' => {
            s.push(code(hex(4, "u")?)?);
            Ok(at + 5)
        }
        'U' => {
            s.push(code(hex(8, "U")?)?);
            Ok(at + 9)
        }
        'N' => Err("\\N{...} escapes are not supported".into()),
        // `backslashreplace` turned the character into an escape whose own
        // backslash this one escapes: the escape's text is the output.
        c if !c.is_ascii() => {
            py_hex_escape(c, s);
            Ok(at + 1)
        }
        other => {
            s.push('\\');
            s.push(other);
            Ok(at + 1)
        }
    }
}

impl Lexer {
    fn new(src: &str) -> Result<Self, TemplateError> {
        let mut toks = Vec::new();
        let mut offs = Vec::new();
        let cs: Vec<char> = src.chars().collect();
        let byte_at: Vec<usize> = src
            .char_indices()
            .map(|(b, _)| b)
            .chain([src.len()])
            .collect();
        let mut i = 0;
        while i < cs.len() {
            let (c, start, before) = (cs[i], i, toks.len());
            if py_space(c) {
                i += 1;
            } else if c == '\'' || c == '"' {
                let mut s = String::new();
                i += 1;
                loop {
                    let Some(&ch) = cs.get(i) else {
                        return err(format!("unterminated string in `{src}`"));
                    };
                    i += 1;
                    if ch == c {
                        break;
                    }
                    if ch == '\\' {
                        i = string_escape(&cs, i, &mut s)
                            .map_err(|e| TemplateError(format!("{e} in `{src}`")))?;
                    } else {
                        s.push(ch);
                    }
                }
                toks.push(Tok::Str(s));
            } else if c.is_ascii_digit() {
                while i < cs.len() && (cs[i].is_ascii_digit() || cs[i] == '_') {
                    i += 1;
                }
                // Right after a dot the digits are a subscript, never a float: `x.0.1` is `x[0][1]`.
                let subscript = start > 0 && cs[start - 1] == '.';
                let float =
                    !subscript && i + 1 < cs.len() && cs[i] == '.' && cs[i + 1].is_ascii_digit();
                if float {
                    i += 1;
                    while i < cs.len() && cs[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let text: String = cs[start..i].iter().filter(|&&c| c != '_').collect();
                toks.push(if float {
                    Tok::Float(
                        text.parse()
                            .map_err(|_| TemplateError(format!("bad number {text}")))?,
                    )
                } else {
                    Tok::Int(
                        text.parse()
                            .map_err(|_| TemplateError(format!("bad number {text}")))?,
                    )
                });
            } else if c.is_alphabetic() || c == '_' {
                while i < cs.len() && (cs[i].is_alphanumeric() || cs[i] == '_') {
                    i += 1;
                }
                toks.push(Tok::Name(cs[start..i].iter().collect()));
            } else {
                let rest: String = cs[i..cs.len().min(i + 2)].iter().collect();
                let Some(op) = OPS.iter().find(|op| rest.starts_with(**op)) else {
                    return err(format!("unexpected `{c}` in `{src}`"));
                };
                toks.push(Tok::Op(op));
                i += op.chars().count();
            }
            if toks.len() > before {
                offs.push(byte_at[start]);
            }
        }
        offs.push(src.len());
        Ok(Lexer {
            toks,
            offs,
            at: 0,
            tuple_in: false,
            depth: 0,
        })
    }

    /// One step of the descent into a nested expression, under [`MAX_NESTING`]. Every cycle of the
    /// grammar enters through this: `expr` (parentheses, brackets, braces, call and subscript
    /// arguments, the `else` branch), `not` and unary `-`.
    fn nested<T>(
        &mut self,
        step: impl FnOnce(&mut Self) -> Result<T, TemplateError>,
    ) -> Result<T, TemplateError> {
        if self.depth == MAX_NESTING {
            let at = self.offs[self.at.min(self.toks.len())];
            return err(format!(
                "template nesting deeper than {MAX_NESTING} at byte {at} of the expression"
            ));
        }
        self.depth += 1;
        let r = step(self);
        self.depth -= 1;
        r
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }

    fn peek_name(&self, n: &str) -> bool {
        matches!(self.peek(), Some(Tok::Name(x)) if x == n)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Op(o)) if *o == op) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn eat_name(&mut self, n: &str) -> bool {
        if self.peek_name(n) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn name(&mut self) -> Result<String, TemplateError> {
        match self.toks.get(self.at).cloned() {
            Some(Tok::Name(n)) => {
                self.at += 1;
                Ok(n)
            }
            other => err(format!("expected a name, found {other:?}")),
        }
    }

    fn expect_op(&mut self, op: &str) -> Result<(), TemplateError> {
        if self.eat_op(op) {
            Ok(())
        } else {
            err(format!("expected `{op}`, found {:?}", self.peek()))
        }
    }

    fn end(&self, src: &str) -> Result<(), TemplateError> {
        match self.peek() {
            None => Ok(()),
            Some(t) => err(format!("trailing {t:?} in `{src}`")),
        }
    }

    fn expr(&mut self) -> Result<Expr, TemplateError> {
        self.nested(Self::conditional)
    }

    fn conditional(&mut self) -> Result<Expr, TemplateError> {
        let e = self.or()?;
        if self.eat_name("if") {
            let cond = self.or()?;
            let els = if self.eat_name("else") {
                Some(Box::new(self.expr()?))
            } else {
                None
            };
            return Ok(Expr::Cond(Box::new(cond), Box::new(e), els));
        }
        Ok(e)
    }

    fn or(&mut self) -> Result<Expr, TemplateError> {
        let mut e = self.and()?;
        while self.eat_name("or") {
            e = Expr::Or(Box::new(e), Box::new(self.and()?));
        }
        Ok(e)
    }

    fn and(&mut self) -> Result<Expr, TemplateError> {
        let mut e = self.not()?;
        while self.eat_name("and") {
            e = Expr::And(Box::new(e), Box::new(self.not()?));
        }
        Ok(e)
    }

    fn not(&mut self) -> Result<Expr, TemplateError> {
        if self.eat_name("not") {
            return Ok(Expr::Not(Box::new(self.nested(Self::not)?)));
        }
        self.compare()
    }

    fn compare(&mut self) -> Result<Expr, TemplateError> {
        let mut e = self.concat()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op("==")) => BinOp::Eq,
                Some(Tok::Op("!=")) => BinOp::Ne,
                Some(Tok::Op("<")) => BinOp::Lt,
                Some(Tok::Op("<=")) => BinOp::Le,
                Some(Tok::Op(">")) => BinOp::Gt,
                Some(Tok::Op(">=")) => BinOp::Ge,
                Some(Tok::Name(n)) if n == "in" => BinOp::In,
                Some(Tok::Name(n))
                    if n == "not"
                        && matches!(self.toks.get(self.at + 1), Some(Tok::Name(m)) if m == "in") =>
                {
                    self.at += 1;
                    BinOp::NotIn
                }
                _ => return Ok(e),
            };
            self.at += 1;
            self.tuple_in = matches!(op, BinOp::In | BinOp::NotIn);
            let rhs = self.concat();
            self.tuple_in = false;
            e = Expr::Bin(Box::new(e), op, Box::new(rhs?));
        }
    }

    fn concat(&mut self) -> Result<Expr, TemplateError> {
        let mut e = self.add()?;
        while self.eat_op("~") {
            e = Expr::Bin(Box::new(e), BinOp::Concat, Box::new(self.add()?));
        }
        Ok(e)
    }

    fn add(&mut self) -> Result<Expr, TemplateError> {
        let mut e = self.mul()?;
        loop {
            let op = if self.eat_op("+") {
                BinOp::Add
            } else if self.eat_op("-") {
                BinOp::Sub
            } else {
                return Ok(e);
            };
            e = Expr::Bin(Box::new(e), op, Box::new(self.mul()?));
        }
    }

    fn mul(&mut self) -> Result<Expr, TemplateError> {
        let mut e = self.unary()?;
        loop {
            let op = if self.eat_op("*") {
                BinOp::Mul
            } else if self.eat_op("//") {
                BinOp::FloorDiv
            } else if self.eat_op("/") {
                BinOp::Div
            } else if self.eat_op("%") {
                BinOp::Mod
            } else {
                return Ok(e);
            };
            e = Expr::Bin(Box::new(e), op, Box::new(self.unary()?));
        }
    }

    fn unary(&mut self) -> Result<Expr, TemplateError> {
        if self.eat_op("-") {
            return Ok(Expr::Neg(Box::new(self.nested(Self::unary)?)));
        }
        let mut e = self.postfix()?;
        loop {
            if self.eat_op("|") {
                let name = self.name()?;
                let CallArgs {
                    args,
                    kwargs,
                    unpacks,
                } = if self.eat_op("(") {
                    self.args()?
                } else {
                    CallArgs::default()
                };
                e = Expr::Filter(Box::new(e), name, args, kwargs, unpacks);
            } else if self.eat_name("is") {
                let negate = self.eat_name("not");
                let name = self.name()?;
                let args = self.test_args()?;
                e = Expr::Test(Box::new(e), name, args, negate);
            } else {
                return Ok(e);
            }
        }
    }

    /// A test's arguments, as jinja2 reads them: a parenthesised list as a
    /// call's, or the one primary expression (with its subscripts and
    /// attributes) that follows the name, as `is sameas false` has. A word
    /// that continues the enclosing expression (`else`, `if`, `or`, `and`,
    /// `in`, `is`, `not`) opens no argument.
    fn test_args(&mut self) -> Result<Vec<Expr>, TemplateError> {
        if self.eat_op("(") {
            let CallArgs {
                args,
                kwargs,
                unpacks,
            } = self.args()?;
            if !kwargs.is_empty() || !unpacks.is_empty() {
                return err("a test takes no keyword argument");
            }
            return Ok(args);
        }
        let opens = match self.peek() {
            Some(Tok::Name(n)) => !matches!(
                n.as_str(),
                "else" | "if" | "or" | "and" | "in" | "is" | "not"
            ),
            Some(Tok::Str(_) | Tok::Int(_) | Tok::Float(_) | Tok::Op("[" | "{")) => true,
            _ => false,
        };
        if opens {
            Ok(vec![self.postfix()?])
        } else {
            Ok(Vec::new())
        }
    }

    fn postfix(&mut self) -> Result<Expr, TemplateError> {
        let mut e = self.primary()?;
        loop {
            if self.eat_op(".") {
                e = match self.peek() {
                    Some(&Tok::Int(n)) => {
                        self.at += 1;
                        Expr::Index(Box::new(e), Box::new(Expr::Lit(Value::from(n))))
                    }
                    _ => Expr::Attr(Box::new(e), self.name()?),
                };
            } else if self.eat_op("[") {
                let lo = self.slice_part()?;
                if self.eat_op(":") {
                    let hi = self.slice_part()?;
                    let step = if self.eat_op(":") {
                        self.slice_part()?
                    } else {
                        None
                    };
                    self.expect_op("]")?;
                    e = Expr::Slice(Box::new(e), lo, hi, step);
                } else {
                    self.expect_op("]")?;
                    let Some(lo) = lo else {
                        return err("empty subscript");
                    };
                    e = Expr::Index(Box::new(e), lo);
                }
            } else if self.eat_op("(") {
                let CallArgs {
                    args,
                    kwargs,
                    unpacks,
                } = self.args()?;
                e = Expr::Call(Box::new(e), args, kwargs, unpacks);
            } else {
                return Ok(e);
            }
        }
    }

    /// One part of a subscript: `None` when it is omitted, the next token
    /// being the `:` or `]` that ends it.
    fn slice_part(&mut self) -> Result<Option<Box<Expr>>, TemplateError> {
        if matches!(self.peek(), Some(Tok::Op(":" | "]"))) {
            return Ok(None);
        }
        Ok(Some(Box::new(self.expr()?)))
    }

    /// Call arguments after `(`, through `)`: the positional, then the keyword (`name = expr`)
    /// and the `**` mappings in any order among themselves, as Python reads them (a positional
    /// argument after a keyword or a `**` one is refused, as it is a syntax error there).
    fn args(&mut self) -> Result<CallArgs, TemplateError> {
        let mut out = CallArgs::default();
        if self.eat_op(")") {
            return Ok(out);
        }
        loop {
            let is_kw = matches!(self.peek(), Some(Tok::Name(_)))
                && matches!(self.toks.get(self.at + 1), Some(Tok::Op("=")));
            let unpacks = matches!(self.peek(), Some(Tok::Op("*")))
                && matches!(self.toks.get(self.at + 1), Some(Tok::Op("*")));
            if unpacks {
                self.at += 2;
                out.unpacks.push(self.expr()?);
            } else if is_kw {
                let k = self.name()?;
                self.expect_op("=")?;
                // Python's tuple is `tojson`'s `separators`, which reads it as a pair.
                self.tuple_in = k == "separators";
                out.kwargs.push((k, self.expr()?));
            } else {
                if !out.kwargs.is_empty() || !out.unpacks.is_empty() {
                    return err("positional argument after keyword argument");
                }
                out.args.push(self.expr()?);
            }
            if self.eat_op(")") {
                return Ok(out);
            }
            self.expect_op(",")?;
        }
    }

    fn primary(&mut self) -> Result<Expr, TemplateError> {
        let tuple_ok = std::mem::take(&mut self.tuple_in);
        let Some(t) = self.toks.get(self.at).cloned() else {
            return err("expression ends early");
        };
        self.at += 1;
        Ok(match t {
            Tok::Str(s) if s.len() > 64 => Expr::LitShared(Arc::new(Value::String(s))),
            Tok::Str(s) => Expr::Lit(Value::String(s)),
            Tok::Int(i) => Expr::Lit(Value::from(i)),
            Tok::Float(f) => Expr::Lit(Value::from(f)),
            Tok::Name(n) => match n.as_str() {
                "true" | "True" => Expr::Lit(Value::Bool(true)),
                "false" | "False" => Expr::Lit(Value::Bool(false)),
                "none" | "None" => Expr::Lit(Value::Null),
                _ => Expr::Name(n),
            },
            Tok::Op("(") => {
                let e = self.expr()?;
                if self.peek() == Some(&Tok::Op(",")) {
                    if !tuple_ok {
                        return err(
                            "a tuple literal outside the right side of `in` is not supported",
                        );
                    }
                    let mut items = vec![e];
                    while self.eat_op(",") && !self.eat_op(")") {
                        items.push(self.expr()?);
                        if self.peek() != Some(&Tok::Op(",")) {
                            self.expect_op(")")?;
                            break;
                        }
                    }
                    return Ok(Expr::List(items));
                }
                self.expect_op(")")?;
                e
            }
            Tok::Op("[") => {
                let mut items = Vec::new();
                while !self.eat_op("]") {
                    items.push(self.expr()?);
                    if !self.eat_op(",") {
                        self.expect_op("]")?;
                        break;
                    }
                }
                Expr::List(items)
            }
            Tok::Op("{") => {
                let mut items = Vec::new();
                while !self.eat_op("}") {
                    let k = self.expr()?;
                    self.expect_op(":")?;
                    items.push((k, self.expr()?));
                    if !self.eat_op(",") {
                        self.expect_op("}")?;
                        break;
                    }
                }
                Expr::Dict(items)
            }
            other @ Tok::Op(_) => return err(format!("unexpected {other:?}")),
        })
    }
}

// ---------------------------------------------------------------- values

/// A namespace's attributes, in the order they were first set.
type Ns = Rc<RefCell<Vec<(String, V)>>>;

/// Python's `range(start, stop, step)`; `step` is never 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PyRange {
    start: i64,
    stop: i64,
    step: i64,
}

impl PyRange {
    fn len(self) -> usize {
        let (a, b, s) = (
            i128::from(self.start),
            i128::from(self.stop),
            i128::from(self.step),
        );
        let n = if s > 0 {
            if b > a { (b - a + s - 1) / s } else { 0 }
        } else if a > b {
            (a - b - s - 1) / -s
        } else {
            0
        };
        usize::try_from(n).unwrap_or(usize::MAX)
    }

    /// Item `i`, which must be under [`PyRange::len`].
    fn item(self, i: usize) -> i64 {
        let i = i64::try_from(i).expect("a range item index fits i64");
        self.start + i * self.step
    }

    fn items(self) -> Vec<Value> {
        (0..self.len()).map(|i| Value::from(self.item(i))).collect()
    }

    /// Python's `repr`.
    fn repr(self) -> String {
        if self.step == 1 {
            format!("range({}, {})", self.start, self.stop)
        } else {
            format!("range({}, {}, {})", self.start, self.stop, self.step)
        }
    }
}

#[derive(Clone)]
enum V {
    Undef,
    Val(Value),
    Shared(Arc<Value>),
    Ns(Ns),
    Range(PyRange),
    Macro(Arc<Macro>),
}

impl std::fmt::Debug for V {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.view().fmt(f)
    }
}

impl From<Value> for V {
    #[inline]
    fn from(v: Value) -> Self {
        match &v {
            Value::Null | Value::Bool(_) | Value::Number(_) => V::Val(v),
            Value::String(s) if s.len() <= 64 => V::Val(v),
            Value::Array(a) if a.is_empty() => V::Val(v),
            Value::Object(o) if o.is_empty() => V::Val(v),
            _ => V::Shared(Arc::new(v)),
        }
    }
}

#[derive(Clone, Copy)]
enum VRef<'a> {
    Undef,
    J(&'a Value),
    Ns(&'a Ns),
    Range(&'a PyRange),
    Macro(&'a Arc<Macro>),
}

impl std::fmt::Debug for VRef<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VRef::Undef => write!(f, "Undef"),
            VRef::J(v) => f.debug_tuple("J").field(v).finish(),
            VRef::Ns(ns) => f.debug_tuple("Ns").field(ns).finish(),
            VRef::Range(r) => f.debug_tuple("Range").field(r).finish(),
            VRef::Macro(m) => f.debug_tuple("Macro").field(m).finish(),
        }
    }
}

/// Whether a `for` loop body reads its `loop` variable, and whether it can observe
/// `loop.previtem` / `loop.nextitem` (anything other than the nine scalar `loop.*` fields).
fn loop_usage(body: &[Node], targets: &[String]) -> (bool, bool) {
    if targets.iter().any(|t| t == "loop") {
        return (false, false);
    }
    let (mut uses, mut neighbors) = (false, false);
    scan_loop_nodes(body, &mut uses, &mut neighbors);
    (uses, neighbors)
}

fn scan_loop_nodes(nodes: &[Node], uses: &mut bool, neighbors: &mut bool) {
    for n in nodes {
        match n {
            Node::Text(_) | Node::Break | Node::Continue | Node::Macro(_) => {}
            Node::Out(e) => scan_loop_expr(e, uses, neighbors),
            Node::If(arms, els) => {
                for (c, b) in arms {
                    scan_loop_expr(c, uses, neighbors);
                    scan_loop_nodes(b, uses, neighbors);
                }
                scan_loop_nodes(els, uses, neighbors);
            }
            Node::Generation(b) => scan_loop_nodes(b, uses, neighbors),
            Node::Set { name, attr, value } => {
                if name == "loop" && attr.is_some() {
                    *uses = true;
                }
                match value {
                    SetValue::Expr(e) => scan_loop_expr(e, uses, neighbors),
                    SetValue::Capture(b) => scan_loop_nodes(b, uses, neighbors),
                }
            }
            Node::For { iter, filter, .. } => {
                scan_loop_expr(iter, uses, neighbors);
                if let Some(f) = filter {
                    scan_loop_expr(f, uses, neighbors);
                }
            }
        }
    }
}

fn scan_loop_expr(e: &Expr, uses: &mut bool, neighbors: &mut bool) {
    match e {
        Expr::Lit(_) | Expr::LitShared(_) => {}
        Expr::Name(n) => {
            if n == "loop" {
                *uses = true;
                *neighbors = true;
            }
        }
        Expr::Attr(obj, attr) => {
            if matches!(&**obj, Expr::Name(n) if n == "loop") {
                *uses = true;
                if !matches!(
                    attr.as_str(),
                    "index0"
                        | "index"
                        | "first"
                        | "last"
                        | "length"
                        | "revindex"
                        | "revindex0"
                        | "depth"
                        | "depth0"
                ) {
                    *neighbors = true;
                }
            } else {
                scan_loop_expr(obj, uses, neighbors);
            }
        }
        Expr::List(xs) => {
            for x in xs {
                scan_loop_expr(x, uses, neighbors);
            }
        }
        Expr::Dict(kvs) => {
            for (k, v) in kvs {
                scan_loop_expr(k, uses, neighbors);
                scan_loop_expr(v, uses, neighbors);
            }
        }
        Expr::Index(a, b) | Expr::Bin(a, _, b) | Expr::And(a, b) | Expr::Or(a, b) => {
            scan_loop_expr(a, uses, neighbors);
            scan_loop_expr(b, uses, neighbors);
        }
        Expr::Slice(o, lo, hi, step) => {
            scan_loop_expr(o, uses, neighbors);
            for bound in [lo, hi, step].into_iter().flatten() {
                scan_loop_expr(bound, uses, neighbors);
            }
        }
        Expr::Call(callee, args, kwargs, unpacks) => {
            // Method calls on `loop` (e.g. `loop.keys()`, `loop.get('previtem')`) pass
            // `Expr::Attr(Expr::Name("loop"), method)` as `callee`; non-scalar method names
            // mark `neighbors = true` automatically.
            scan_loop_expr(callee, uses, neighbors);
            for x in args {
                scan_loop_expr(x, uses, neighbors);
            }
            for (_, x) in kwargs {
                scan_loop_expr(x, uses, neighbors);
            }
            for x in unpacks {
                scan_loop_expr(x, uses, neighbors);
            }
        }
        Expr::Filter(x, _, args, kwargs, unpacks) => {
            scan_loop_expr(x, uses, neighbors);
            for a in args {
                scan_loop_expr(a, uses, neighbors);
            }
            for (_, a) in kwargs {
                scan_loop_expr(a, uses, neighbors);
            }
            for a in unpacks {
                scan_loop_expr(a, uses, neighbors);
            }
        }
        Expr::Test(x, _, args, _) => {
            scan_loop_expr(x, uses, neighbors);
            for a in args {
                scan_loop_expr(a, uses, neighbors);
            }
        }
        Expr::Not(x) | Expr::Neg(x) => scan_loop_expr(x, uses, neighbors),
        Expr::Cond(c, t, e) => {
            scan_loop_expr(c, uses, neighbors);
            scan_loop_expr(t, uses, neighbors);
            if let Some(e) = e {
                scan_loop_expr(e, uses, neighbors);
            }
        }
    }
}

/// Where a value must be plain JSON: an element of a list or dict literal,
/// or `tojson`'s input.
#[derive(Clone, Copy)]
enum JsonUse {
    Element,
    ToJson,
}

impl V {
    #[inline]
    fn view(&self) -> VRef<'_> {
        match self {
            V::Undef => VRef::Undef,
            V::Val(v) => VRef::J(v),
            V::Shared(v) => VRef::J(v),
            V::Ns(ns) => VRef::Ns(ns),
            V::Range(r) => VRef::Range(r),
            V::Macro(m) => VRef::Macro(m),
        }
    }

    #[inline]
    fn as_json(&self) -> Option<&Value> {
        match self {
            V::Val(v) => Some(v),
            V::Shared(v) => Some(v),
            _ => None,
        }
    }

    fn truthy(&self) -> bool {
        match self.view() {
            VRef::Undef => false,
            VRef::Ns(_) | VRef::Macro(_) => true,
            VRef::Range(r) => r.len() > 0,
            VRef::J(v) => match v {
                Value::Null => false,
                Value::Bool(b) => *b,
                Value::Number(n) => float(n) != 0.0,
                Value::String(s) => !s.is_empty(),
                Value::Array(a) => !a.is_empty(),
                Value::Object(o) => !o.is_empty(),
            },
        }
    }

    /// The JSON value, where only a JSON value can go: jinja2 keeps an
    /// undefined value, a namespace or a range in a list or dict (this
    /// engine refuses them by name), and `tojson` refuses them as
    /// `json.dumps` does.
    fn into_json(self, at: JsonUse) -> Result<Value, TemplateError> {
        let kind = match self {
            V::Val(v) => return Ok(v),
            V::Shared(v) => return Ok(Arc::unwrap_or_clone(v)),
            V::Macro(m) => return err(format!("macro {} used as a value", m.name)),
            V::Undef => "an undefined value",
            V::Ns(_) => "a namespace",
            V::Range(_) => "a range",
        };
        err(match at {
            JsonUse::Element => format!("{kind} inside a list or dict is not supported"),
            JsonUse::ToJson => format!("tojson of {kind}: not JSON serializable"),
        })
    }

    /// Python's `str()`.
    fn render(&self, out: &mut String) -> Result<(), TemplateError> {
        match self.view() {
            VRef::Undef => {}
            VRef::J(Value::String(s)) => out.push_str(s),
            _ => self.repr(out)?,
        }
        Ok(())
    }

    /// Python's `repr()` (jinja2's `Undefined` for an undefined value).
    fn repr(&self, out: &mut String) -> Result<(), TemplateError> {
        self.repr_in(out, &mut Vec::new())
    }

    /// `repr()` inside the namespaces in `open`: a namespace that holds
    /// itself prints its attributes as `{...}` there, as Python's recursion
    /// guard on a dict's `repr` does.
    fn repr_in(
        &self,
        out: &mut String,
        open: &mut Vec<*const RefCell<Vec<(String, V)>>>,
    ) -> Result<(), TemplateError> {
        match self.view() {
            VRef::Undef => out.push_str("Undefined"),
            VRef::J(v) => py_repr(v, out),
            VRef::Range(r) => out.push_str(&r.repr()),
            VRef::Ns(ns) if open.contains(&Rc::as_ptr(ns)) => out.push_str("<Namespace {...}>"),
            VRef::Ns(ns) => {
                open.push(Rc::as_ptr(ns));
                out.push_str("<Namespace {");
                for (i, (k, v)) in ns.borrow().iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    py_str_repr(k, out);
                    out.push_str(": ");
                    v.repr_in(out, open)?;
                }
                out.push_str("}>");
                open.pop();
            }
            VRef::Macro(m) => return err(format!("macro {} rendered as a value", m.name)),
        }
        Ok(())
    }
}

/// Python's `repr()` of a JSON value.
fn py_repr(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("None"),
        Value::Bool(true) => out.push_str("True"),
        Value::Bool(false) => out.push_str("False"),
        Value::Number(n) => py_number(n, out),
        Value::String(s) => py_str_repr(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_str_repr(k, out);
                out.push_str(": ");
                py_repr(x, out);
            }
            out.push('}');
        }
    }
}

/// An integer as Python prints it, a float as `float.__repr__` (which
/// `json.dumps` uses too), and a number past `f64` (`1e999`, which a
/// caller's serde_json with `arbitrary_precision` keeps as text) as it came.
fn py_number(n: &serde_json::Number, out: &mut String) {
    if let Some(i) = n.as_i64() {
        let _ = write!(out, "{i}");
    } else if let Some(u) = n.as_u64() {
        let _ = write!(out, "{u}");
    } else {
        let text = n.to_string();
        if text.contains(['.', 'e', 'E'])
            && let Some(f) = n.as_f64()
        {
            py_float(f, out);
        } else {
            out.push_str(&text);
        }
    }
}

/// The number as Python's `float` reads it: a number past `f64` (`1e999`,
/// which `as_f64` refuses under `arbitrary_precision`) is an infinity.
fn float(n: &serde_json::Number) -> f64 {
    n.as_f64().unwrap_or_else(|| {
        n.to_string()
            .parse()
            .expect("a JSON number reads as an f64")
    })
}

/// `float.__repr__` of a finite float: the shortest digits that read back
/// to it, in positional notation when the decimal exponent is in -4..16,
/// else as `d.ddde±XX`.
fn py_float(f: f64, out: &mut String) {
    // `{:e}` prints the same shortest digits, as `d.ddde<exp>`.
    let sci = format!("{:e}", f.abs());
    let (mantissa, exp) = sci.split_once('e').expect("{:e} prints an exponent");
    let exp: i32 = exp.parse().expect("{:e} prints an integer exponent");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if f.is_sign_negative() {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_len = usize::try_from(exp).expect("non-negative") + 1;
            let (int, frac) = if digits.len() > int_len {
                digits.split_at(int_len)
            } else {
                (digits.as_str(), "")
            };
            out.push_str(int);
            out.extend(std::iter::repeat_n('0', int_len.saturating_sub(int.len())));
            out.push('.');
            out.push_str(if frac.is_empty() { "0" } else { frac });
        } else {
            out.push_str("0.");
            let zeros = usize::try_from(-exp - 1).expect("positive");
            out.extend(std::iter::repeat_n('0', zeros));
            out.push_str(&digits);
        }
    } else {
        let (first, rest) = digits.split_at(1);
        out.push_str(first);
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
}

/// A float as a C++ `ostream` writes a double by default: `%g` with six significant digits, the
/// shorter of positional and scientific notation, trailing zeros dropped (`1250`, `0.1`, `100000`,
/// `1.23457e+06`, `1e-05`).
fn cpp_float(f: f64, out: &mut String) {
    if f.is_sign_negative() {
        out.push('-');
    }
    let f = f.abs();
    if f == 0.0 {
        out.push('0');
        return;
    }
    // `%e` at five decimals names the exponent after rounding to six digits, which picks the form.
    let sci = format!("{f:.5e}");
    let (mantissa, exp) = sci.split_once('e').expect("{:e} prints an exponent");
    let exp: i32 = exp.parse().expect("{:e} prints an integer exponent");
    if (-4..6).contains(&exp) {
        let decimals = usize::try_from(5 - exp).expect("exp is below 6");
        let fixed = format!("{f:.decimals$}");
        out.push_str(if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.')
        } else {
            &fixed
        });
    } else {
        out.push_str(mantissa.trim_end_matches('0').trim_end_matches('.'));
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
}

/// Python's `str.isprintable` past ASCII. The standard library's debug
/// escape leaves a character alone exactly when it is printable by that
/// definition (general category not Other or Separator), except these
/// ranges, which it escapes as default-ignorable while Python prints them.
fn py_printable(c: char) -> bool {
    const PRINTED: [(u32, u32); 9] = [
        (0x034F, 0x034F),
        (0x115F, 0x1160),
        (0x17B4, 0x17B5),
        (0x180B, 0x180D),
        (0x180F, 0x180F),
        (0x3164, 0x3164),
        (0xFE00, 0xFE0F),
        (0xFFA0, 0xFFA0),
        (0xE0100, 0xE01EF),
    ];
    if c.is_ascii() {
        return (' '..='~').contains(&c);
    }
    let u = u32::from(c);
    if PRINTED.iter().any(|&(lo, hi)| (lo..=hi).contains(&u)) {
        return true;
    }
    // Not the first character: the escape then looks at printability only.
    let s = format!("a{c}");
    s.escape_debug().eq(s.chars())
}

/// Python's `repr()` of a string: single quotes unless the string holds a
/// `'` and no `"`; `\\`, the quote, `\n`, `\r`, `\t` escaped, and every
/// other character that is not printable as `\xhh`, `\uhhhh` or
/// `\Uhhhhhhhh`.
fn py_str_repr(s: &str, out: &mut String) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if py_printable(c) => out.push(c),
            c => py_hex_escape(c, out),
        }
    }
    out.push(quote);
}

/// Python's escape of a character by its code point: `\xhh`, `\uhhhh` or
/// `\Uhhhhhhhh`, lower-case hex.
fn py_hex_escape(c: char, out: &mut String) {
    let u = u32::from(c);
    let _ = if u < 0x100 {
        write!(out, "\\x{u:02x}")
    } else if u < 0x1_0000 {
        write!(out, "\\u{u:04x}")
    } else {
        write!(out, "\\U{u:08x}")
    };
}

/// `json.dumps` options, as the HF environment's `tojson` passes them.
struct JsonStyle {
    floats: Floats,
    ensure_ascii: bool,
    /// The text of one indent level; `None` is the one-line form.
    indent: Option<String>,
    item_sep: String,
    key_sep: String,
    sort_keys: bool,
}

impl JsonStyle {
    /// `json.dumps`'s defaults as `tojson` sets them (`ensure_ascii` off).
    fn plain() -> Self {
        JsonStyle {
            floats: Floats::Python,
            ensure_ascii: false,
            indent: None,
            item_sep: ", ".into(),
            key_sep: ": ".into(),
            sort_keys: false,
        }
    }

    fn dumps(&self, v: &Value) -> String {
        let mut s = String::new();
        self.value(v, 0, &mut s);
        s
    }

    fn newline(&self, level: usize, s: &mut String) {
        if let Some(ind) = &self.indent {
            s.push('\n');
            for _ in 0..level {
                s.push_str(ind);
            }
        }
    }

    fn value(&self, v: &Value, level: usize, s: &mut String) {
        match v {
            Value::Null => s.push_str("null"),
            Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => match (self.floats, n.is_f64()) {
                (Floats::Cpp, true) => cpp_float(n.as_f64().unwrap_or(0.0), s),
                _ => py_number(n, s),
            },
            Value::String(x) => self.string(x, s),
            Value::Array(a) if a.is_empty() => s.push_str("[]"),
            Value::Object(o) if o.is_empty() => s.push_str("{}"),
            Value::Array(a) => {
                s.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        s.push_str(&self.item_sep);
                    }
                    self.newline(level + 1, s);
                    self.value(x, level + 1, s);
                }
                self.newline(level, s);
                s.push(']');
            }
            Value::Object(o) => {
                let mut items: Vec<(&String, &Value)> = o.iter().collect();
                if self.sort_keys {
                    items.sort_by(|a, b| a.0.cmp(b.0));
                }
                s.push('{');
                for (i, (k, x)) in items.into_iter().enumerate() {
                    if i > 0 {
                        s.push_str(&self.item_sep);
                    }
                    self.newline(level + 1, s);
                    self.string(k, s);
                    s.push_str(&self.key_sep);
                    self.value(x, level + 1, s);
                }
                self.newline(level, s);
                s.push('}');
            }
        }
    }

    /// A JSON string as `json.dumps` writes it: `"`, `\\` and the control
    /// characters escaped (`\b`, `\f`, `\n`, `\r`, `\t` by name), and under
    /// `ensure_ascii` everything past `~` as `\uhhhh` (UTF-16 pairs).
    fn string(&self, x: &str, s: &mut String) {
        s.push('"');
        let mut units = [0u16; 2];
        for c in x.chars() {
            match c {
                '"' => s.push_str("\\\""),
                '\\' => s.push_str("\\\\"),
                '\u{8}' => s.push_str("\\b"),
                '\u{c}' => s.push_str("\\f"),
                '\n' => s.push_str("\\n"),
                '\r' => s.push_str("\\r"),
                '\t' => s.push_str("\\t"),
                c if c < ' ' || (self.ensure_ascii && c > '~') => {
                    for u in c.encode_utf16(&mut units) {
                        let _ = write!(s, "\\u{u:04x}");
                    }
                }
                c => s.push(c),
            }
        }
        s.push('"');
    }
}

/// `tojson`'s arguments: `ensure_ascii`, `indent`, `separators`, `sort_keys`,
/// in that order or by name.
fn tojson_style(
    args: &[V],
    kwargs: &[(&str, V)],
    floats: Floats,
) -> Result<JsonStyle, TemplateError> {
    const NAMES: [&str; 4] = ["ensure_ascii", "indent", "separators", "sort_keys"];
    if args.len() > NAMES.len() {
        return err("tojson takes at most 4 positional arguments");
    }
    let mut given: [Option<&V>; 4] = [None; 4];
    for (i, a) in args.iter().enumerate() {
        given[i] = Some(a);
    }
    for (k, a) in kwargs {
        let Some(i) = NAMES.iter().position(|n| n == k) else {
            return err(format!("tojson({k}=...) is not supported"));
        };
        if given[i].is_some() {
            return err(format!("tojson: {k} given twice"));
        }
        given[i] = Some(a);
    }
    let [ascii, indent, separators, sort_keys] = given;
    let mut style = JsonStyle::plain();
    style.floats = floats;
    style.ensure_ascii = ascii.is_some_and(V::truthy);
    style.sort_keys = sort_keys.is_some_and(V::truthy);
    style.indent = match indent.map(V::view) {
        None | Some(VRef::J(Value::Null)) => None,
        Some(VRef::J(Value::String(s))) => Some(s.clone()),
        Some(VRef::J(Value::Bool(b))) => Some(" ".repeat(usize::from(*b))),
        Some(VRef::J(Value::Number(n))) if n.is_i64() => Some(
            " ".repeat(
                n.as_i64()
                    .and_then(|i| usize::try_from(i).ok())
                    .unwrap_or(0),
            ),
        ),
        Some(other) => {
            return err(format!(
                "tojson indent must be a count or a string, not {other:?}"
            ));
        }
    };
    if style.indent.is_some() {
        style.item_sep = ",".into();
    }
    match separators.map(V::view) {
        None | Some(VRef::J(Value::Null)) => {}
        Some(VRef::J(Value::Array(p))) => match p.as_slice() {
            [Value::String(item), Value::String(key)] => {
                style.item_sep.clone_from(item);
                style.key_sep.clone_from(key);
            }
            _ => return err("tojson separators must be a pair of strings"),
        },
        Some(_) => return err("tojson separators must be a pair of strings"),
    }
    Ok(style)
}

// ---------------------------------------------------------------- render

/// What a node asks of the loop around it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    Break,
    Continue,
}

/// Macro calls nested deeper than this are an error, not a stack overflow.
const MAX_MACRO_DEPTH: usize = 64;

struct Renderer {
    frames: Vec<HashMap<String, V>>,
    /// The lowest frame a lookup reads besides the globals (frame 0): a macro
    /// body sees its own frames and the template's top level, never its
    /// caller's.
    floor: usize,
    /// Macro calls in progress.
    calls: usize,
    /// How `tojson` writes a float.
    floats: Floats,
    out: String,
}

impl Renderer {
    fn lookup(&self, name: &str) -> V {
        self.frames[self.floor..]
            .iter()
            .rev()
            .find_map(|f| f.get(name).cloned())
            .or_else(|| {
                (self.floor > 0)
                    .then(|| self.frames[0].get(name).cloned())
                    .flatten()
            })
            .unwrap_or(V::Undef)
    }

    fn assign(&mut self, name: String, v: V) {
        if let Some(f) = self.frames.last_mut() {
            f.insert(name, v);
        }
    }

    /// Renders `nodes` until one asks its loop to break or continue.
    fn nodes(&mut self, nodes: &[Node]) -> Result<Flow, TemplateError> {
        for n in nodes {
            let flow = self.node(n)?;
            if flow != Flow::Next {
                return Ok(flow);
            }
        }
        Ok(Flow::Next)
    }

    fn node(&mut self, n: &Node) -> Result<Flow, TemplateError> {
        match n {
            Node::Text(t) => self.out.push_str(t),
            Node::Out(e) => {
                let v = self.eval(e)?;
                v.render(&mut self.out)?;
            }
            Node::Macro(m) => self.assign(m.name.clone(), V::Macro(Arc::clone(m))),
            Node::Generation(body) => {
                self.frames.push(HashMap::new());
                let r = self.nodes(body);
                self.frames.pop();
                r?;
            }
            Node::Break => return Ok(Flow::Break),
            Node::Continue => return Ok(Flow::Continue),
            Node::If(arms, els) => {
                for (cond, body) in arms {
                    if self.eval(cond)?.truthy() {
                        return self.nodes(body);
                    }
                }
                return self.nodes(els);
            }
            Node::Set { name, attr, value } => {
                let v = match value {
                    SetValue::Expr(e) => self.eval(e)?,
                    SetValue::Capture(body) => {
                        let out = std::mem::take(&mut self.out);
                        self.frames.push(HashMap::new());
                        let result = self.nodes(body);
                        self.frames.pop();
                        let captured = std::mem::replace(&mut self.out, out);
                        let flow = result?;
                        if flow != Flow::Next {
                            return Ok(flow);
                        }
                        V::from(Value::String(captured))
                    }
                };
                match attr {
                    None => self.assign(name.clone(), v),
                    Some(a) => match (self.lookup(name), v) {
                        (_, V::Macro(m)) => {
                            return err(format!("macro {} used as a value", m.name));
                        }
                        (V::Ns(ns), v) => ns_set(&ns, a, v),
                        _ => return err(format!("set {name}.{a}: {name} is not a namespace")),
                    },
                }
            }
            Node::For {
                targets,
                iter,
                filter,
                body,
                uses_loop,
                uses_loop_neighbors,
            } => {
                let mut items: Vec<V> = match for_items(self.eval(iter)?) {
                    Ok(items) => items,
                    Err(other) if matches!(other.view(), VRef::Undef | VRef::J(Value::Null)) => {
                        Vec::new()
                    }
                    Err(other) => return err(format!("cannot iterate {other:?}")),
                };
                if let Some(cond) = filter {
                    let mut kept = Vec::with_capacity(items.len());
                    for item in items {
                        self.frames.push(bind_targets(targets, &item)?);
                        let keep = self.eval(cond).map(|v| v.truthy());
                        self.frames.pop();
                        if keep? {
                            kept.push(item);
                        }
                    }
                    items = kept;
                }
                let len = items.len();
                for i in 0..len {
                    let mut frame = bind_targets(targets, &items[i])?;
                    if *uses_loop {
                        let mut lp = serde_json::json!({
                            "index0": i, "index": i + 1, "first": i == 0, "last": i + 1 == len,
                            "length": len, "revindex": len - i, "revindex0": len - i - 1,
                            "depth": 1, "depth0": 0,
                        });
                        if *uses_loop_neighbors {
                            if i > 0
                                && let Some(prev) = items[i - 1].as_json()
                            {
                                lp["previtem"] = prev.clone();
                            }
                            if i + 1 < len
                                && let Some(next) = items[i + 1].as_json()
                            {
                                lp["nextitem"] = next.clone();
                            }
                        }
                        frame
                            .entry("loop".to_owned())
                            .or_insert_with(|| V::from(lp));
                    }
                    self.frames.push(frame);
                    let r = self.nodes(body);
                    self.frames.pop();
                    if r? == Flow::Break {
                        break;
                    }
                }
            }
        }
        Ok(Flow::Next)
    }

    fn eval(&mut self, e: &Expr) -> Result<V, TemplateError> {
        Ok(match e {
            Expr::Lit(v) => V::Val(v.clone()),
            Expr::LitShared(v) => V::Shared(Arc::clone(v)),
            Expr::Name(n) => {
                let v = self.lookup(n);
                if self.floor > 0
                    && matches!(v, V::Undef)
                    && matches!(n.as_str(), "varargs" | "kwargs" | "caller")
                {
                    return err(format!("a macro body naming {n} is not supported"));
                }
                v
            }
            Expr::List(items) => V::from(Value::Array(
                items
                    .iter()
                    .map(|x| self.eval(x)?.into_json(JsonUse::Element))
                    .collect::<Result<_, _>>()?,
            )),
            Expr::Dict(items) => {
                let mut m = Map::new();
                for (k, v) in items {
                    let kv = self.eval(k)?;
                    let key = match kv.view() {
                        VRef::J(Value::String(s)) => s.clone(),
                        other => return err(format!("dict key must be a string, got {other:?}")),
                    };
                    m.insert(key, self.eval(v)?.into_json(JsonUse::Element)?);
                }
                V::from(Value::Object(m))
            }
            Expr::Attr(obj, name) => get_attr(&self.eval(obj)?, name),
            Expr::Index(obj, idx) => {
                let o = self.eval(obj)?;
                let i = self.eval(idx)?;
                index(&o, &i)
            }
            Expr::Slice(obj, lo, hi, step) => {
                let o = self.eval(obj)?;
                let mut part = |x: &Option<Box<Expr>>| match x {
                    Some(x) => slice_bound(&self.eval(x)?),
                    None => Ok(None),
                };
                let (lo, hi, step) = (part(lo)?, part(hi)?, part(step)?);
                slice(&o, lo, hi, step)?
            }
            Expr::Call(callee, args, kwargs, unpacks) => {
                self.call(callee, args, kwargs, unpacks)?
            }
            Expr::Filter(x, name, args, kwargs, unpacks) => {
                let v = self.eval(x)?;
                let (args, kwargs) = self.eval_args(args, kwargs, unpacks)?;
                filter(v, name, &args, &borrowed(&kwargs), self.floats)?
            }
            Expr::Test(x, name, args, negate) => {
                let v = self.eval(x)?;
                let args: Vec<V> = args
                    .iter()
                    .map(|a| self.eval(a))
                    .collect::<Result<_, _>>()?;
                V::from(Value::Bool(test(&v, name, &args)? != *negate))
            }
            Expr::Not(x) => V::from(Value::Bool(!self.eval(x)?.truthy())),
            Expr::Neg(x) => {
                let xv = self.eval(x)?;
                match xv.view() {
                    VRef::J(Value::Number(n)) => match n.as_i64() {
                        Some(i) => V::from(Value::from(
                            i.checked_neg()
                                .ok_or_else(|| TemplateError("integer overflow".into()))?,
                        )),
                        None => {
                            let text = n.to_string();
                            if text.contains(['.', 'e', 'E']) {
                                V::from(finite(-float(n))?)
                            } else {
                                let neg = match text.strip_prefix('-') {
                                    Some(digits) => digits.to_owned(),
                                    None => format!("-{text}"),
                                };
                                V::from(serde_json::from_str::<Value>(&neg).map_err(|e| {
                                    TemplateError(format!("cannot negate integer {text}: {e}"))
                                })?)
                            }
                        }
                    },
                    other => return err(format!("cannot negate {other:?}")),
                }
            }
            Expr::And(a, b) => {
                let l = self.eval(a)?;
                if l.truthy() { self.eval(b)? } else { l }
            }
            Expr::Or(a, b) => {
                let l = self.eval(a)?;
                if l.truthy() { l } else { self.eval(b)? }
            }
            Expr::Cond(cond, then, els) => {
                if self.eval(cond)?.truthy() {
                    self.eval(then)?
                } else {
                    match els {
                        Some(x) => self.eval(x)?,
                        None => V::Undef,
                    }
                }
            }
            Expr::Bin(a, op, b) => {
                let l = self.eval(a)?;
                let r = self.eval(b)?;
                binop(&l, *op, &r)?
            }
        })
    }

    /// The arguments of a call as values, evaluated in the caller's scope: the positional, and
    /// the keyword with the `**` mappings' items after them. A `**` argument must be a mapping (an
    /// object), and no two keyword arguments may name one key: Python refuses both.
    #[allow(
        clippy::type_complexity,
        reason = "positional and keyword values, read once by the caller"
    )]
    fn eval_args(
        &mut self,
        args: &[Expr],
        kwargs: &[(String, Expr)],
        unpacks: &[Expr],
    ) -> Result<(Vec<V>, Vec<(String, V)>), TemplateError> {
        let args: Vec<V> = args
            .iter()
            .map(|a| self.eval(a))
            .collect::<Result<_, _>>()?;
        let mut kwargs: Vec<(String, V)> = kwargs
            .iter()
            .map(|(k, a)| Ok((k.clone(), self.eval(a)?)))
            .collect::<Result<_, _>>()?;
        for u in unpacks {
            let uv = self.eval(u)?;
            let VRef::J(Value::Object(m)) = uv.view() else {
                return err("** argument must be a mapping");
            };
            for (k, v) in m {
                if kwargs.iter().any(|(name, _)| name == k) {
                    return err(format!(
                        "{k} given twice: two keyword arguments or a keyword argument and a ** \
                         mapping name one key"
                    ));
                }
                kwargs.push((k.clone(), V::from(v.clone())));
            }
        }
        Ok((args, kwargs))
    }

    fn call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        kwargs: &[(String, Expr)],
        unpacks: &[Expr],
    ) -> Result<V, TemplateError> {
        let (args, kwargs) = self.eval_args(args, kwargs, unpacks)?;
        if let Expr::Name(n) = callee
            && let V::Macro(m) = self.lookup(n)
        {
            return self.call_macro(&m, args, &borrowed(&kwargs));
        }
        let kwargs = borrowed(&kwargs);
        match callee {
            Expr::Name(n) if n == "namespace" => namespace(args, kwargs),
            Expr::Name(n) if n == "raise_exception" => {
                let msg = match (args.as_slice(), kwargs.as_slice()) {
                    ([m], []) | ([], [("message", m)]) => to_str(m)?,
                    _ => return err("raise_exception() takes 1 argument (message)"),
                };
                err(format!("{REFUSAL}{msg}"))
            }
            Expr::Name(n) if n == "range" => range(&args, &kwargs),
            Expr::Name(n) if n == "dict" => dict(&args, &kwargs),
            Expr::Attr(obj, method) => {
                let o = self.eval(obj)?;
                call_method(&o, method, &args, &kwargs)
            }
            other => err(format!("unsupported call {other:?}")),
        }
    }

    /// Runs macro `m` on `args` and `kwargs` (evaluated in the caller's scope by
    /// [`Renderer::eval_args`]); its value is the body's output.
    fn call_macro(
        &mut self,
        m: &Arc<Macro>,
        args: Vec<V>,
        kwargs: &[(&str, V)],
    ) -> Result<V, TemplateError> {
        let name = &m.name;
        if args.len() > m.params.len() {
            return err(format!(
                "macro {name} takes at most {} argument(s), {} given",
                m.params.len(),
                args.len()
            ));
        }
        let mut given: Vec<Option<V>> = args.into_iter().map(Some).collect();
        given.resize(m.params.len(), None);
        for (k, v) in kwargs {
            let Some(i) = m.params.iter().position(|(p, _)| p == k) else {
                return err(format!("macro {name} takes no argument {k}"));
            };
            if given[i].is_some() {
                return err(format!("macro {name}: argument {k} given twice"));
            }
            given[i] = Some(v.clone());
        }
        if self.calls >= MAX_MACRO_DEPTH {
            return err(format!(
                "macro {name}: calls nested deeper than {MAX_MACRO_DEPTH}"
            ));
        }
        let floor = self.floor;
        let out = std::mem::take(&mut self.out);
        self.frames.push(HashMap::new());
        self.floor = self.frames.len() - 1;
        self.calls += 1;
        let r = self.macro_body(m, given);
        self.calls -= 1;
        self.frames.pop();
        self.floor = floor;
        let body = std::mem::replace(&mut self.out, out);
        r.map(|_| V::from(Value::String(body)))
    }

    /// Binds the parameters in the frame [`Renderer::call_macro`] pushed (a
    /// default is evaluated there, after the parameters before it) and
    /// renders the body.
    fn macro_body(&mut self, m: &Macro, given: Vec<Option<V>>) -> Result<Flow, TemplateError> {
        for ((p, default), v) in m.params.iter().zip(given) {
            let v = match (v, default) {
                (Some(v), _) => v,
                (None, Some(d)) => self.eval(d)?,
                (None, None) => V::Undef,
            };
            self.assign(p.clone(), v);
        }
        self.nodes(&m.body)
    }
}

/// A loop item bound to the loop's target names (unpacked when there are
/// several).
fn bind_targets(targets: &[String], item: &V) -> Result<HashMap<String, V>, TemplateError> {
    let mut frame = HashMap::new();
    if targets.len() == 1 {
        frame.insert(targets[0].clone(), item.clone());
        return Ok(frame);
    }
    let VRef::J(Value::Array(parts)) = item.view() else {
        return err(format!("cannot unpack a non-sequence into {targets:?}"));
    };
    if parts.len() != targets.len() {
        return err(format!(
            "cannot unpack {} values into {targets:?}",
            parts.len()
        ));
    }
    for (t, p) in targets.iter().zip(parts) {
        frame.insert(t.clone(), V::from(p.clone()));
    }
    Ok(frame)
}

/// Sets `ns.name`, in place when it is already set (a dict keeps a key's
/// position).
fn ns_set(ns: &Ns, name: &str, v: V) {
    let mut attrs = ns.borrow_mut();
    match attrs.iter_mut().find(|(k, _)| k == name) {
        Some(slot) => slot.1 = v,
        None => attrs.push((name.to_owned(), v)),
    }
}

/// `namespace(mapping_or_pairs, **kwargs)`: jinja2's `dict(*args, **kwargs)`.
fn namespace(args: Vec<V>, kwargs: Vec<(&str, V)>) -> Result<V, TemplateError> {
    let ns: Ns = Rc::new(RefCell::new(Vec::new()));
    match args.as_slice() {
        [] => {}
        [arg] => match arg.view() {
            VRef::J(Value::Object(m)) => {
                for (k, v) in m {
                    ns_set(&ns, k, V::from(v.clone()));
                }
            }
            VRef::J(Value::Array(pairs)) => {
                for p in pairs {
                    let Some([Value::String(k), v]) = p.as_array().map(Vec::as_slice) else {
                        return err(format!(
                            "namespace() takes a mapping or a list of (string, value) pairs, got {p}"
                        ));
                    };
                    ns_set(&ns, k, V::from(v.clone()));
                }
            }
            other => {
                return err(format!(
                    "namespace() takes a mapping or a list of pairs, not {other:?}"
                ));
            }
        },
        _ => return err("namespace() takes at most 1 positional argument"),
    }
    for (k, v) in kwargs {
        if let V::Macro(m) = v {
            return err(format!("macro {} used as a value", m.name));
        }
        ns_set(&ns, k, v);
    }
    Ok(V::Ns(ns))
}

/// `range(stop)`, `range(start, stop[, step])`: integers, step not 0.
fn range(args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    if !kwargs.is_empty() {
        return err("range() takes no keyword arguments");
    }
    let ints: Vec<i64> = args
        .iter()
        .map(|a| {
            as_i64(a).ok_or_else(|| TemplateError(format!("range() takes integers, not {a:?}")))
        })
        .collect::<Result<_, _>>()?;
    let (start, stop, step) = match ints.as_slice() {
        [stop] => (0, *stop, 1),
        [start, stop] => (*start, *stop, 1),
        [start, stop, step] => (*start, *stop, *step),
        _ => return err("range() takes 1 to 3 arguments"),
    };
    if step == 0 {
        return err("range() step must not be zero");
    }
    Ok(V::Range(PyRange { start, stop, step }))
}

fn as_i64(v: &V) -> Option<i64> {
    match v.view() {
        VRef::J(Value::Number(n)) => n.as_i64(),
        _ => None,
    }
}

fn get_attr(o: &V, name: &str) -> V {
    match o.view() {
        VRef::Ns(ns) => ns
            .borrow()
            .iter()
            .find(|(k, _)| k == name)
            .map_or(V::Undef, |(_, v)| v.clone()),
        VRef::J(Value::Object(m)) => m.get(name).cloned().map_or(V::Undef, V::from),
        VRef::Range(r) => match name {
            "start" => V::from(Value::from(r.start)),
            "stop" => V::from(Value::from(r.stop)),
            "step" => V::from(Value::from(r.step)),
            _ => V::Undef,
        },
        _ => V::Undef,
    }
}

/// Position `i` (negative from the end) of `len` items, if there is one.
fn position(i: i64, len: usize) -> Option<usize> {
    let n = i64::try_from(len).unwrap_or(i64::MAX);
    let i = if i < 0 { i + n } else { i };
    usize::try_from(i).ok().filter(|&i| i < len)
}

fn index(o: &V, i: &V) -> V {
    match (o.view(), i.view()) {
        (VRef::J(Value::Object(m)), VRef::J(Value::String(k))) => {
            m.get(k).cloned().map_or(V::Undef, V::from)
        }
        (VRef::Ns(_), VRef::J(Value::String(k))) => get_attr(o, k),
        (VRef::J(Value::String(s)), VRef::J(Value::Number(n))) => {
            let Some(i) = n.as_i64() else { return V::Undef };
            position(i, s.chars().count())
                .and_then(|i| s.chars().nth(i))
                .map_or(V::Undef, |c| V::from(Value::String(c.to_string())))
        }
        (VRef::J(Value::Array(a)), VRef::J(Value::Number(n))) => {
            let Some(i) = n.as_i64() else { return V::Undef };
            position(i, a.len())
                .map(|i| a[i].clone())
                .map_or(V::Undef, V::from)
        }
        (VRef::Range(r), VRef::J(Value::Number(n))) => {
            let Some(i) = n.as_i64() else { return V::Undef };
            position(i, r.len()).map_or(V::Undef, |i| V::from(Value::from(r.item(i))))
        }
        _ => V::Undef,
    }
}

/// A slice part's value: an integer, or `None` for `none` (as omitted).
fn slice_bound(v: &V) -> Result<Option<i64>, TemplateError> {
    match v.view() {
        VRef::J(Value::Null) => Ok(None),
        VRef::J(Value::Number(n)) if n.is_i64() => Ok(n.as_i64()),
        other => err(format!(
            "slice indices must be integers or none, not {other:?}"
        )),
    }
}

/// The positions `[start:stop:step]` visits in a sequence of `len` items, in
/// visiting order: Python's `range(*slice(start, stop, step).indices(len))`.
/// A negative bound counts from the end; a bound past either end clamps to
/// it; an omitted one is the end the step walks from, or towards.
fn slice_positions(len: usize, start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<usize> {
    let n = i64::try_from(len).unwrap_or(i64::MAX);
    // What a clamped bound can name: a backward walk stops before position
    // 0, a forward one after position n - 1.
    let (lo, hi) = if step > 0 { (0, n) } else { (-1, n - 1) };
    let bound = |b: Option<i64>, omitted: i64| match b {
        None => omitted,
        Some(i) if i < 0 => i.saturating_add(n).max(lo),
        Some(i) => i.min(hi),
    };
    let (first, end) = if step > 0 {
        (bound(start, lo), bound(stop, hi))
    } else {
        (bound(start, hi), bound(stop, lo))
    };
    std::iter::successors(Some(first), |i| i.checked_add(step))
        .take_while(|&i| if step > 0 { i < end } else { i > end })
        .filter_map(|i| usize::try_from(i).ok())
        .collect()
}

/// `o[lo:hi:step]` of a list or a string (by character).
fn slice(o: &V, lo: Option<i64>, hi: Option<i64>, step: Option<i64>) -> Result<V, TemplateError> {
    let step = match step {
        None => 1,
        Some(0) => return err("slice step cannot be zero"),
        Some(s) => s,
    };
    match o.view() {
        VRef::J(Value::Array(a)) => Ok(V::from(Value::Array(
            slice_positions(a.len(), lo, hi, step)
                .into_iter()
                .map(|i| a[i].clone())
                .collect(),
        ))),
        VRef::J(Value::String(s)) => {
            let cs: Vec<char> = s.chars().collect();
            Ok(V::from(Value::String(
                slice_positions(cs.len(), lo, hi, step)
                    .into_iter()
                    .map(|i| cs[i])
                    .collect(),
            )))
        }
        other => err(format!("cannot slice {other:?}")),
    }
}

/// Codepoints whose title case (Python's `str.capitalize` on a first
/// character) is not their upper case: Python 3.12's tables, `chr(c).title()
/// != chr(c).upper()`, 135 codepoints.
fn title_is_not_upper(c: char) -> bool {
    matches!(
        u32::from(c),
        0x00DF
            | 0x01C4..=0x01CC
            | 0x01F1..=0x01F3
            | 0x0587
            | 0x10D0..=0x10FA
            | 0x10FD..=0x10FF
            | 0x1F80..=0x1FAF
            | 0x1FB2..=0x1FB4
            | 0x1FB7
            | 0x1FBC
            | 0x1FC2..=0x1FC4
            | 0x1FC7
            | 0x1FCC
            | 0x1FF2..=0x1FF4
            | 0x1FF7
            | 0x1FFC
            | 0xFB00..=0xFB06
            | 0xFB13..=0xFB17
    )
}

/// Python's `str.capitalize`: the first character in title case, the rest
/// lowered in the context of the whole string (a final sigma after the first
/// character is still final).
fn capitalize(s: &str) -> Result<String, TemplateError> {
    let Some(first) = s.chars().next() else {
        return Ok(String::new());
    };
    if title_is_not_upper(first) {
        return err(format!(
            "capitalize: the title case of U+{:04X} is not its upper case",
            u32::from(first)
        ));
    }
    // A first character has nothing before it, so its lower case in context
    // is its plain lower case: drop that many bytes of the lowered string.
    let lower = s.to_lowercase();
    let skip: usize = first.to_lowercase().map(char::len_utf8).sum();
    Ok(first.to_uppercase().chain(lower[skip..].chars()).collect())
}

/// Checks a method's arguments: at most `max` positional ones, no keywords.
fn positional(
    method: &str,
    args: &[V],
    kwargs: &[(&str, V)],
    max: usize,
) -> Result<(), TemplateError> {
    if !kwargs.is_empty() {
        return err(format!("{method}() takes no keyword arguments"));
    }
    if args.len() > max {
        return err(match max {
            0 => format!("{method}() takes no arguments"),
            1 => format!("{method}() takes at most 1 argument"),
            2 if method == "get" => "get() takes 1 or 2 arguments".to_owned(),
            _ => format!("{method}() takes at most {max} arguments"),
        });
    }
    Ok(())
}

fn call_method(o: &V, method: &str, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    Ok(match (o.view(), method) {
        (VRef::J(Value::Object(m)), "items" | "keys" | "values") => {
            positional(method, args, kwargs, 0)?;
            V::from(Value::Array(match method {
                "items" => m
                    .iter()
                    .map(|(k, v)| Value::Array(vec![Value::String(k.clone()), v.clone()]))
                    .collect(),
                "keys" => m.keys().map(|k| Value::String(k.clone())).collect(),
                _ => m.values().cloned().collect(),
            }))
        }
        (VRef::J(Value::Object(m)), "get") => {
            positional(method, args, kwargs, 2)?;
            let k = match args.first().map(V::view) {
                Some(VRef::J(Value::String(k))) if args.len() <= 2 => k,
                Some(other) if args.len() <= 2 => {
                    return err(format!("get() needs a string key, not {other:?}"));
                }
                _ => return err("get() takes 1 or 2 arguments"),
            };
            match m.get(k) {
                Some(v) => V::from(v.clone()),
                None => args.get(1).cloned().unwrap_or_else(|| V::from(Value::Null)),
            }
        }
        // Python's `list.count` and `list.index`, an item being the one given where the two are `==`;
        // `index` of an item the list does not hold is an error, as Python raises.
        (VRef::J(Value::Array(items)), "count" | "index") => {
            positional(method, args, kwargs, 1)?;
            let Some(VRef::J(given)) = args.first().map(V::view) else {
                return err(format!("{method}() takes a value, not {:?}", args.first()));
            };
            V::from(if method == "count" {
                Value::from(items.iter().filter(|item| json_eq(item, given)).count())
            } else {
                match items.iter().position(|item| json_eq(item, given)) {
                    Some(at) => Value::from(at),
                    None => return err(format!("index(): {given} is not in the list")),
                }
            })
        }
        (VRef::J(Value::String(s)), "strip" | "lstrip" | "rstrip") => {
            positional(method, args, kwargs, 1)?;
            // Python's rule: no argument (or `none`) strips whitespace, a string
            // strips any of its characters.
            let set: Option<Vec<char>> = match args.first().map(V::view) {
                None | Some(VRef::J(Value::Null)) => None,
                Some(VRef::J(Value::String(c))) => Some(c.chars().collect()),
                Some(other) => return err(format!("{method}() takes a string, not {other:?}")),
            };
            let strips = |c: char| set.as_ref().map_or(py_space(c), |s| s.contains(&c));
            V::from(Value::String(
                match method {
                    "strip" => s.trim_matches(strips),
                    "lstrip" => s.trim_start_matches(strips),
                    _ => s.trim_end_matches(strips),
                }
                .to_owned(),
            ))
        }
        (VRef::J(Value::String(s)), "split") => {
            let given = bind_args("split()", ["sep", "maxsplit"], args, kwargs)?;
            V::from(Value::Array(
                split(s, given[0], given[1])?
                    .into_iter()
                    .map(Value::String)
                    .collect(),
            ))
        }
        (VRef::J(Value::String(s)), "startswith" | "endswith") => {
            positional(method, args, kwargs, 3)?;
            let Some(VRef::J(Value::String(affix))) = args.first().map(V::view) else {
                return err(format!("{method}() takes a string, not {:?}", args.first()));
            };
            let bound = |i: usize| {
                args.get(i)
                    .map(slice_bound)
                    .transpose()
                    .map(Option::flatten)
            };
            V::from(Value::Bool(tail_match(
                s,
                affix,
                bound(1)?,
                bound(2)?,
                method == "endswith",
            )))
        }
        (VRef::J(Value::String(s)), "format") => {
            V::from(Value::String(str_format(s, args, kwargs)?))
        }
        (other, m) => return err(format!("no method {m}() on {other:?}")),
    })
}

/// Python's `str.format` for the replacement fields a chat template writes: `{}` (the next
/// positional argument), `{N}` (the Nth), `{name}` (a keyword argument), each with an optional `!s` or
/// `!r` conversion, and `{{` and `}}` for a brace. Each value is Python's `str()` of it
/// (`format(value, '')`); an argument no field names is ignored, as Python ignores it. What Python
/// accepts and this engine does not is refused by name, never written differently: a format
/// spec (`{:>3}`), the `!a` conversion, an attribute or an index (`{0.x}`, `{0[k]}`), a field in a
/// spec. What Python refuses is refused: a positional or keyword argument missing, `{}` and `{0}`
/// mixed in one string, a brace that is single.
fn str_format(s: &str, args: &[V], kwargs: &[(&str, V)]) -> Result<String, TemplateError> {
    /// How the fields of the string so far number their arguments.
    #[derive(PartialEq)]
    enum Numbering {
        Unset,
        Auto,
        Manual,
    }
    let mut out = String::with_capacity(s.len());
    let mut numbering = Numbering::Unset;
    let mut next = 0usize;
    let mut rest = s;
    while let Some(at) = rest.find(['{', '}']) {
        out.push_str(&rest[..at]);
        let brace = &rest[at..];
        let doubled = brace.as_bytes().get(1) == Some(&brace.as_bytes()[0]);
        if doubled {
            out.push_str(&brace[..1]);
            rest = &brace[2..];
            continue;
        }
        if brace.starts_with('}') {
            return err("format(): single '}' encountered in format string");
        }
        // The field's text, up to the brace that closes it.
        let mut depth = 0usize;
        let mut end = None;
        for (i, c) in brace.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else {
            return err(if brace.len() == 1 {
                "format(): single '{' encountered in format string"
            } else {
                "format(): expected '}' before end of string"
            });
        };
        let field = &brace[1..end];
        rest = &brace[end + 1..];
        let (name_conv, spec) = field.split_once(':').unwrap_or((field, ""));
        let (name, conversion) = name_conv.split_once('!').unwrap_or((name_conv, ""));
        if !spec.is_empty() {
            return err(format!(
                "format(): the format spec {spec:?} is not supported (a field is {{}}, {{N}} or {{name}}, with !s or !r)"
            ));
        }
        let value = if name.is_empty() || name.bytes().all(|b| b.is_ascii_digit()) {
            let index = if name.is_empty() {
                if numbering == Numbering::Manual {
                    return err(
                        "format(): cannot switch from manual field specification to automatic field numbering",
                    );
                }
                numbering = Numbering::Auto;
                next += 1;
                next - 1
            } else {
                if numbering == Numbering::Auto {
                    return err(
                        "format(): cannot switch from automatic field numbering to manual field specification",
                    );
                }
                numbering = Numbering::Manual;
                name.parse::<usize>().map_err(|_| {
                    TemplateError(format!("format(): too many decimal digits in {name:?}"))
                })?
            };
            args.get(index).ok_or_else(|| {
                TemplateError(format!(
                    "format(): replacement index {index} out of range for positional args tuple ({} given)",
                    args.len()
                ))
            })?
        } else if name.chars().all(|c| c.is_alphanumeric() || c == '_')
            && !name.starts_with(|c: char| c.is_ascii_digit())
        {
            &kwargs
                .iter()
                .find(|(k, _)| *k == name)
                .ok_or_else(|| TemplateError(format!("format(): no keyword argument {name}")))?
                .1
        } else {
            return err(format!(
                "format(): the field {name:?} is not supported (attribute and index access, or a name that is not an identifier)"
            ));
        };
        match conversion {
            "" | "s" => value.render(&mut out)?,
            "r" => value.repr(&mut out)?,
            other => {
                return err(format!(
                    "format(): the conversion !{other} is not supported (!s and !r are)"
                ));
            }
        }
    }
    out.push_str(rest);
    Ok(out)
}

/// CPython's `tailmatch`: whether `s[start:end]` starts (or ends) with
/// `affix`, by character, where a start past the end matches nothing, not
/// even an empty affix.
fn tail_match(s: &str, affix: &str, start: Option<i64>, end: Option<i64>, at_end: bool) -> bool {
    if start.is_none() && end.is_none() {
        return if at_end {
            s.ends_with(affix)
        } else {
            s.starts_with(affix)
        };
    }
    let cs: Vec<char> = s.chars().collect();
    let a: Vec<char> = affix.chars().collect();
    let len = i64::try_from(cs.len()).unwrap_or(i64::MAX);
    let alen = i64::try_from(a.len()).unwrap_or(i64::MAX);
    let from_end = |i: i64| if i < 0 { (i + len).max(0) } else { i };
    let end = end.map_or(len, from_end).min(len);
    let start = start.map_or(0, from_end);
    if end - alen < start {
        return false;
    }
    let at = if at_end { end - alen } else { start };
    let at = usize::try_from(at).expect("a position inside the string");
    cs[at..at + a.len()] == a[..]
}

/// Python's `str.split(sep, maxsplit)`: on `sep` (a non-empty string), or on
/// runs of whitespace with the ends' whitespace dropped when `sep` is absent
/// or `none`; at most `maxsplit` splits when it is given and not negative.
fn split(s: &str, sep: Option<&V>, maxsplit: Option<&V>) -> Result<Vec<String>, TemplateError> {
    let max = match maxsplit.map(V::view) {
        None => None,
        Some(VRef::J(Value::Number(n))) if n.is_i64() => {
            n.as_i64().and_then(|m| usize::try_from(m).ok())
        }
        Some(other) => {
            return err(format!(
                "split() maxsplit must be an integer, not {other:?}"
            ));
        }
    };
    match sep.map(V::view) {
        None | Some(VRef::J(Value::Null)) => Ok(split_whitespace(s, max)),
        Some(VRef::J(Value::String(sep))) if sep.is_empty() => err("split(): empty separator"),
        Some(VRef::J(Value::String(sep))) => Ok(match max {
            Some(m) => s
                .splitn(m.saturating_add(1), sep.as_str())
                .map(str::to_owned)
                .collect(),
            None => s.split(sep.as_str()).map(str::to_owned).collect(),
        }),
        Some(other) => err(format!("split() takes a string separator, not {other:?}")),
    }
}

/// `str.split()` with no separator: the words between runs of whitespace; past
/// `max` splits, the rest of the string (its leading whitespace dropped) is
/// the last word.
fn split_whitespace(s: &str, max: Option<usize>) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s.trim_start_matches(py_space);
    while !rest.is_empty() {
        if max.is_some_and(|m| out.len() == m) {
            out.push(rest.to_owned());
            break;
        }
        let end = rest.find(py_space).unwrap_or(rest.len());
        out.push(rest[..end].to_owned());
        rest = rest[end..].trim_start_matches(py_space);
    }
    out
}

fn filter(
    v: V,
    name: &str,
    args: &[V],
    kwargs: &[(&str, V)],
    floats: Floats,
) -> Result<V, TemplateError> {
    if name == "tojson" {
        let style = tojson_style(args, kwargs, floats)?;
        return Ok(V::from(Value::String(
            style.dumps(&v.into_json(JsonUse::ToJson)?),
        )));
    }
    if name == "default" {
        return default_filter(v, args, kwargs);
    }
    if name == "replace" {
        return replace_filter(v, args, kwargs);
    }
    if name == "join" {
        return join_filter(v, args, kwargs);
    }
    if matches!(name, "select" | "reject" | "selectattr" | "rejectattr") {
        return select_filter(v, name, args, kwargs);
    }
    if name == "map" {
        return map_filter(v, args, kwargs);
    }
    if name == "unique" {
        return unique_filter(v, args, kwargs);
    }
    match name {
        "int" => return int_filter(v, args, kwargs),
        "float" => return float_filter(v, args, kwargs),
        "sort" => return sort_filter(v, args, kwargs),
        "dictsort" => return dictsort_filter(v, args, kwargs),
        _ => {}
    }
    if !args.is_empty() || !kwargs.is_empty() {
        return err(format!("|{name} takes no arguments"));
    }
    Ok(match name {
        "from_json" => match v.view() {
            VRef::J(Value::String(s)) => V::from(
                serde_json::from_str::<Value>(s)
                    .map_err(|e| TemplateError(format!("from_json: {e}")))?,
            ),
            other => return err(format!("from_json on a non-string {other:?}")),
        },
        "length" | "count" => V::from(Value::from(match v.view() {
            VRef::J(Value::Array(a)) => a.len(),
            VRef::J(Value::Object(o)) => o.len(),
            VRef::J(Value::String(s)) => s.chars().count(),
            VRef::Range(r) => r.len(),
            // jinja2's Undefined has length 0.
            VRef::Undef => 0,
            other => {
                let kind = match other {
                    VRef::J(Value::Null) => "none",
                    VRef::J(Value::Bool(_)) => "bool",
                    VRef::J(Value::Number(n)) if n.is_f64() => "float",
                    VRef::J(_) => "int",
                    VRef::Ns(_) => "namespace",
                    _ => "macro",
                };
                return err(format!("|{name}: {kind} has no length"));
            }
        })),
        // jinja2's `do_items`: a mapping's pairs, nothing for undefined.
        "items" => V::from(Value::Array(match v.view() {
            VRef::J(Value::Object(m)) => m
                .iter()
                .map(|(k, v)| Value::Array(vec![Value::String(k.clone()), v.clone()]))
                .collect(),
            VRef::Undef => Vec::new(),
            other => return err(format!("|items needs a mapping, not {other:?}")),
        })),
        "trim" => V::from(Value::String(to_str(&v)?.trim_matches(py_space).to_owned())),
        // No autoescape, so jinja2's `Markup(value)`: the value's `str()`.
        "string" | "safe" => V::from(Value::String(to_str(&v)?)),
        "lower" => V::from(Value::String(to_str(&v)?.to_lowercase())),
        "upper" => V::from(Value::String(to_str(&v)?.to_uppercase())),
        "capitalize" => V::from(Value::String(capitalize(&to_str(&v)?)?)),
        // jinja2's `do_list`: `list(value)` — a sequence's copy, a string's characters, a
        // mapping's keys, a range's items.
        "list" => V::from(Value::Array(match elements(v) {
            Ok(items) => items,
            Err(V::Undef) => return err("|list of an undefined value is an error".to_owned()),
            Err(other) => {
                return err(format!(
                    "|list needs a list, a mapping, a string or a range, not {other:?}"
                ));
            }
        })),
        other => return err(format!("unsupported filter |{other}")),
    })
}

/// A call's keyword arguments as the builtins take them: each key borrowed from its owned name.
fn borrowed(kwargs: &[(String, V)]) -> Vec<(&str, V)> {
    kwargs
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect()
}

/// What a value is, for an error's "not …".
fn kind_of(v: &V) -> &'static str {
    match v.view() {
        VRef::Undef => "an undefined value",
        VRef::J(Value::Null) => "none",
        VRef::J(Value::Bool(_)) => "a bool",
        VRef::J(Value::Number(_)) => "a number",
        VRef::J(Value::String(_)) => "a string",
        VRef::J(Value::Array(_)) => "a list",
        VRef::J(Value::Object(_)) => "an object",
        VRef::Ns(_) => "a namespace",
        VRef::Range(_) => "a range",
        VRef::Macro(_) => "a macro",
    }
}

/// Python's `dict(mapping, **overrides)`: the mapping's items, then each keyword argument's (a key
/// repeated keeps its place and takes the later value); with no positional argument, the keyword
/// arguments alone. Amazon Ergo's chat template builds a tool's schema with
/// `dict(schema.value, **{key: value})`. Refused by name, as `dict()` raises: two positional
/// arguments, a positional argument that is not an object (a mapping here).
fn dict(args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    if args.len() > 1 {
        return err("dict() takes at most 1 positional argument");
    }
    let mut out = Map::new();
    if let Some(arg) = args.first() {
        match arg.view() {
            VRef::J(Value::Object(m)) => {
                out.extend(m.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            _ => {
                return err(format!(
                    "dict() argument must be a mapping, not {}",
                    kind_of(arg)
                ));
            }
        }
    }
    for (k, v) in kwargs {
        out.insert((*k).to_owned(), v.clone().into_json(JsonUse::Element)?);
    }
    Ok(V::from(Value::Object(out)))
}

/// jinja2's `map(attribute='a.b', default=x)`: each item's attribute, as [`attribute_of`] reads it, `x` standing
/// in for one that is undefined. The filter's other form (`map('filter')`) is refused by name, and so is an item
/// without the attribute and no default (`default=none` is none, as in jinja2), where jinja2 gives an undefined
/// value (no list here holds one). Amazon Ergo's chat template reads the ids of a history's tool calls with
/// `map(attribute='id')`, and Ling 3.3's with `map(attribute='id', default='')`.
fn map_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    if !args.is_empty() {
        return err("|map: only map(attribute=…) is supported");
    }
    let (mut attr, mut default) = (None, None);
    for (k, v) in kwargs {
        match *k {
            "attribute" => attr = Some(v),
            "default" => default = (!matches!(v.view(), VRef::J(Value::Null))).then_some(v),
            other => return err(format!("|map takes no argument `{other}`")),
        }
    }
    let Some(attr) = attr else {
        return err("|map needs attribute=");
    };
    let path = attribute_path("map", attr)?;
    let items = for_items(v).map_err(|other| {
        TemplateError(format!(
            "|map needs a list, a mapping, a string or a range, not {}",
            kind_of(&other)
        ))
    })?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match attribute_of("map", &path, item, default)? {
            V::Undef => {
                let spelled: Vec<String> = path.iter().map(Step::label).collect();
                return err(format!(
                    "|map: attribute `{}` of an item is undefined",
                    spelled.join(".")
                ));
            }
            v => out.push(v.into_json(JsonUse::Element)?),
        }
    }
    Ok(V::from(Value::Array(out)))
}

/// `unique(case_sensitive=False, attribute=None)` as jinja2's `do_unique`: each item once, at its
/// first place and in its own spelling; two items are one where their keys are `==` ([`eq`]: `1`
/// and `1.0`), the key being the item, or its `attribute` (a dotted path or an index, as
/// [`attribute_of`] reads it), with a string key put in lower case unless `case_sensitive` (a
/// number is no string, so it never folds). A key Python cannot hash (a list, an object) is
/// refused by name, as `unique()` raises; so is an item without the attribute, where jinja2 keys
/// it by an undefined value (no list here holds one, as for [`map_filter`]).
fn unique_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args("|unique", ["case_sensitive", "attribute"], args, kwargs)?;
    let case_sensitive = slots[0].is_some_and(V::truthy);
    let path = match slots[1] {
        None => None,
        Some(a) if matches!(a.view(), VRef::J(Value::Null)) => None,
        Some(a) => Some(attribute_path("unique", a)?),
    };
    let items = elements(v).map_err(|other| {
        TemplateError(format!(
            "|unique needs a list, a mapping, a string or a range, not {}",
            kind_of(&other)
        ))
    })?;
    let mut seen: Vec<Value> = Vec::new();
    let mut out: Vec<Value> = Vec::new();
    for item in items {
        let key = match &path {
            None => item.clone(),
            Some(path) => match attribute_of("unique", path, V::from(item.clone()), None)? {
                V::Undef => {
                    let spelled: Vec<String> = path.iter().map(Step::label).collect();
                    return err(format!(
                        "|unique: attribute `{}` of an item is undefined",
                        spelled.join(".")
                    ));
                }
                key => key.into_json(JsonUse::Element)?,
            },
        };
        if matches!(key, Value::Array(_) | Value::Object(_)) {
            return err(format!("|unique: {key} is not a value Python can hash"));
        }
        let key = match key {
            Value::String(s) if !case_sensitive => Value::String(s.to_lowercase()),
            key => key,
        };
        if !seen.iter().any(|kept| json_eq(kept, &key)) {
            seen.push(key);
            out.push(item);
        }
    }
    Ok(V::from(Value::Array(out)))
}

/// Bind positional and keyword arguments once, retaining references to the values.
fn bind_args<'a, const N: usize>(
    callee: &str,
    names: [&str; N],
    args: &'a [V],
    kwargs: &'a [(&str, V)],
) -> Result<[Option<&'a V>; N], TemplateError> {
    if args.len() > N {
        return err(format!("{callee} takes at most {N} arguments"));
    }
    let mut slots = std::array::from_fn(|i| args.get(i));
    for (k, v) in kwargs {
        let Some(i) = names.iter().position(|n| n == k) else {
            return err(format!("{callee} takes no argument {k}"));
        };
        if slots[i].replace(v).is_some() {
            return err(format!("{callee}: {k} given twice"));
        }
    }
    Ok(slots)
}

/// The items a `for` walks in `v`: a list's, a mapping's keys, a string's characters, a range's
/// integers. Any other value comes back as the error, for the caller to name.
fn elements(v: V) -> Result<Vec<Value>, V> {
    match v {
        V::Val(Value::Array(a)) => Ok(a),
        V::Shared(arc) if arc.is_array() => match Arc::unwrap_or_clone(arc) {
            Value::Array(a) => Ok(a),
            _ => unreachable!("checked to be an array"),
        },
        other => match other.view() {
            VRef::J(Value::Object(m)) => Ok(m.keys().cloned().map(Value::String).collect()),
            VRef::J(Value::String(s)) => {
                Ok(s.chars().map(|c| Value::String(c.to_string())).collect())
            }
            VRef::Range(r) => Ok(r.items()),
            _ => Err(other),
        },
    }
}

/// Items for `for` / `|map` wrapped as `V` so loop bindings and filter probes share large
/// subtrees via `Arc` rather than deep-cloning on every variable read.
fn for_items(v: V) -> Result<Vec<V>, V> {
    elements(v).map(|items| items.into_iter().map(V::from).collect())
}

/// `join(d='')` without autoescape: Python's `str()` of each item of a sequence (a mapping's keys,
/// a string's characters; nothing for undefined), the separator's `str()` between them.
fn join_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args("|join", ["d", "attribute"], args, kwargs)?;
    if slots[1].is_some_and(|a| !matches!(a.view(), VRef::J(Value::Null))) {
        return err("|join: attribute is not supported");
    }
    let sep = slots[0].map(to_str).transpose()?.unwrap_or_default();
    let items = match elements(v) {
        Ok(items) => items,
        Err(V::Undef) => Vec::new(),
        Err(other) => {
            return err(format!(
                "|join needs a list, a mapping, a string or a range, not {other:?}"
            ));
        }
    };
    let mut out = String::new();
    for (i, item) in items.into_iter().enumerate() {
        if i > 0 {
            out.push_str(&sep);
        }
        V::from(item).render(&mut out)?;
    }
    Ok(V::from(Value::String(out)))
}

/// One step of an attribute path.
enum Step {
    Key(String),
    Pos(i64),
}

impl Step {
    fn label(&self) -> String {
        match self {
            Step::Key(k) => k.clone(),
            Step::Pos(p) => p.to_string(),
        }
    }
}

/// jinja2's `make_attrgetter` parts: a string splits at its dots, each part a position when it is
/// all digits; an integer is one position.
fn attribute_path(filter: &str, attr: &V) -> Result<Vec<Step>, TemplateError> {
    match attr.view() {
        VRef::J(Value::String(s)) => s
            .split('.')
            .map(|part| {
                if !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) {
                    part.parse().map(Step::Pos).map_err(|_| {
                        TemplateError(format!("|{filter}: attribute position {part} is too large"))
                    })
                } else {
                    Ok(Step::Key(part.to_owned()))
                }
            })
            .collect(),
        VRef::J(Value::Number(n)) if n.is_i64() => {
            Ok(vec![Step::Pos(n.as_i64().expect("integer"))])
        }
        other => err(format!(
            "|{filter}: the attribute must be a string or an integer, not {other:?}"
        )),
    }
}

/// `item` read along `path` as jinja2's `environment.getitem` does: a missing key or position is
/// an undefined value, which `default` stands in for where one is given, and reading a further step
/// of an undefined value is an error.
fn attribute_of(
    filter: &str,
    path: &[Step],
    item: V,
    default: Option<&V>,
) -> Result<V, TemplateError> {
    let mut at = item;
    for (i, step) in path.iter().enumerate() {
        if matches!(at, V::Undef) {
            let spelled: Vec<String> = path.iter().map(Step::label).collect();
            return err(format!(
                "|{filter}: attribute `{}` reads `{}` of an undefined `{}`",
                spelled.join("."),
                step.label(),
                spelled[i - 1]
            ));
        }
        at = match step {
            Step::Key(k) => index(&at, &V::from(Value::String(k.clone()))),
            Step::Pos(p) => index(&at, &V::from(Value::from(*p))),
        };
        if let (V::Undef, Some(default)) = (&at, default) {
            at = default.clone();
        }
    }
    Ok(at)
}

/// `select`, `reject`, `selectattr` and `rejectattr`: the items of a sequence that a test passes
/// (`select`) or fails (`reject`) or, with no test name, the truthy (falsy) ones; the `attr` forms
/// put an item's attribute through the test instead. The test is [`test`], so its names, its
/// arguments and its refusals are the `is` operator's. The result is a list where jinja2's is a
/// generator. Where jinja2 gives an empty result for a value that is no sequence (an undefined
/// value, `none`, `0`, `false`) this refuses it by name.
fn select_filter(v: V, name: &str, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    if !kwargs.is_empty() {
        return err(format!("|{name} takes no keyword arguments"));
    }
    let keep = name.starts_with("select");
    let (path, rest) = if name.ends_with("attr") {
        let [attr, rest @ ..] = args else {
            return err(format!("|{name} needs an attribute name"));
        };
        (Some(attribute_path(name, attr)?), rest)
    } else {
        (None, args)
    };
    let (test_name, test_args) = match rest {
        [] => (None, rest),
        [first, more @ ..] => match first.view() {
            VRef::J(Value::String(t)) => (Some(t.as_str()), more),
            other => {
                return err(format!(
                    "|{name}: the test name must be a string, not {other:?}"
                ));
            }
        },
    };
    let items = for_items(v).map_err(|other| {
        TemplateError(format!(
            "|{name} needs a list, a mapping, a string or a range, not {other:?}"
        ))
    })?;
    let mut kept = Vec::new();
    for item in items {
        let probe = match &path {
            Some(path) => attribute_of(name, path, item.clone(), None)?,
            None => item.clone(),
        };
        let passes = match test_name {
            Some(t) => test(&probe, t, test_args)?,
            None => probe.truthy(),
        };
        if passes == keep {
            kept.push(item.into_json(JsonUse::Element)?);
        }
    }
    Ok(V::from(Value::Array(kept)))
}

/// `replace(old, new, count=None)` without autoescape: Python's `str()` on
/// the input and both strings, then non-overlapping, character-safe replacement.
fn replace_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args("|replace", ["old", "new", "count"], args, kwargs)?;
    let old = slots[0].ok_or_else(|| TemplateError("|replace requires old".into()))?;
    let new = slots[1].ok_or_else(|| TemplateError("|replace requires new".into()))?;
    let count = match slots[2].map(V::view) {
        None | Some(VRef::J(Value::Null)) => usize::MAX,
        Some(VRef::J(Value::Bool(b))) => usize::from(*b),
        Some(VRef::J(Value::Number(n))) if n.is_i64() => {
            usize::try_from(n.as_i64().expect("integer")).unwrap_or(usize::MAX)
        }
        Some(other) => {
            return err(format!(
                "|replace: count must be an integer or none, got {other:?}"
            ));
        }
    };
    let old = match old.view() {
        VRef::J(Value::String(s)) => Cow::Borrowed(s.as_str()),
        _ => Cow::Owned(to_str(old)?),
    };
    let new = match new.view() {
        VRef::J(Value::String(s)) => Cow::Borrowed(s.as_str()),
        _ => Cow::Owned(to_str(new)?),
    };
    let s = match v.view() {
        VRef::J(Value::String(s)) => s.clone(),
        _ => to_str(&v)?,
    };
    if count == 0 || old == new {
        return Ok(V::from(Value::String(s)));
    }
    let mut matches = s.match_indices(old.as_ref()).take(count);
    let Some((first, matched)) = matches.next() else {
        return Ok(V::from(Value::String(s)));
    };
    let mut out = String::with_capacity(s.len());
    out.push_str(&s[..first]);
    out.push_str(new.as_ref());
    let mut end = first + matched.len();
    for (start, matched) in matches {
        out.push_str(&s[end..start]);
        out.push_str(new.as_ref());
        end = start + matched.len();
    }
    out.push_str(&s[end..]);
    Ok(V::from(Value::String(out)))
}

/// jinja2's `default(default_value='', boolean=False)`: the value, or the
/// default when the value is undefined (or, under `boolean`, false).
fn default_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args("|default", ["default_value", "boolean"], args, kwargs)?;
    let boolean = match slots[1].map(V::view) {
        None => false,
        Some(VRef::J(Value::Bool(b))) => *b,
        Some(other) => return err(format!("|default: boolean is {other:?}, not a bool")),
    };
    let missing = matches!(v, V::Undef) || (boolean && !v.truthy());
    Ok(match (missing, slots[0]) {
        (false, _) => v,
        (true, Some(d)) => d.clone(),
        (true, None) => V::from(Value::String(String::new())),
    })
}

/// `int(default=0, base=10)` as jinja2's `do_int`: a number truncated, a string read as Python's
/// `int(str)` and, failing that, as `int(float(str))`; any other value, and a string that is
/// neither, is the default.
fn int_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args("|int", ["default", "base"], args, kwargs)?;
    if slots[1].is_some_and(|b| !matches!(b.view(), VRef::J(v) if v.as_i64() == Some(10))) {
        return err("|int: only base 10 is supported");
    }
    let default = slots[0].cloned().unwrap_or_else(|| V::from(Value::from(0)));
    let truncated = |f: f64| -> Option<Value> {
        // Python's int() of a float: the integer part, exactly (an infinity or a NaN is an error).
        (f.is_finite() && f.abs() < 9.2e18).then(|| Value::from(f.trunc() as i64))
    };
    let got = match v.view() {
        VRef::J(Value::Bool(b)) => Some(Value::from(i64::from(*b))),
        VRef::J(Value::Number(n)) if !n.is_f64() => Some(Value::Number(n.clone())),
        VRef::J(Value::Number(n)) => truncated(float(n)),
        VRef::J(Value::String(s)) => {
            let t = s.trim_matches(py_space);
            t.parse::<i64>()
                .ok()
                .map(Value::from)
                .or_else(|| t.parse::<f64>().ok().and_then(truncated))
        }
        _ => None,
    };
    Ok(got.map_or(default, V::from))
}

/// `float(default=0.0)` as jinja2's `do_float`: a number as a float, a string as Python's
/// `float(str)`; any other value, and a string that is no float, is the default.
fn float_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args("|float", ["default"], args, kwargs)?;
    let default = slots[0]
        .cloned()
        .unwrap_or_else(|| V::from(Value::from(0.0)));
    let got = match v.view() {
        VRef::J(Value::Bool(b)) => Some(f64::from(u8::from(*b))),
        VRef::J(Value::Number(n)) => Some(float(n)),
        VRef::J(Value::String(s)) => s.trim_matches(py_space).parse::<f64>().ok(),
        _ => None,
    };
    match got {
        Some(f) if f.is_finite() => Ok(V::from(Value::from(f))),
        Some(f) => err(format!("|float: {f} is not a finite number")),
        None => Ok(default),
    }
}

/// How two sort keys compare: strings by code point (their lower case unless `case_sensitive`),
/// numbers by value; any other pair is the error Python raises for it.
fn sort_order(
    a: &Value,
    b: &Value,
    case_sensitive: bool,
) -> Result<std::cmp::Ordering, TemplateError> {
    match (a, b) {
        (Value::String(x), Value::String(y)) if case_sensitive => Ok(x.cmp(y)),
        (Value::String(x), Value::String(y)) => Ok(x.to_lowercase().cmp(&y.to_lowercase())),
        (Value::Number(_) | Value::Bool(_), Value::Number(_) | Value::Bool(_)) => {
            numeric_cmp_json(a, b)
                .ok_or_else(|| TemplateError("|sort: the numbers are not comparable".into()))
        }
        _ => err(format!("|sort cannot order {a} and {b}")),
    }
}

/// `sort(reverse=False, case_sensitive=False, attribute=None)` as jinja2's `do_sort`: a stable
/// sort of a sequence's items (by an item's index or key, `attribute`); a mapping sorts its keys.
fn sort_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args(
        "|sort",
        ["reverse", "case_sensitive", "attribute"],
        args,
        kwargs,
    )?;
    let flag = |i: usize| slots[i].is_some_and(V::truthy);
    let mut items = match elements(v) {
        Ok(items) => items,
        Err(other) => return err(format!("|sort needs a list or a mapping, not {other:?}")),
    };
    let attribute = match slots[2].map(V::view) {
        None | Some(VRef::J(Value::Null)) => None,
        Some(VRef::J(a @ (Value::String(_) | Value::Number(_)))) => Some(a.clone()),
        Some(other) => return err(format!("|sort: attribute is {other:?}")),
    };
    let key = |item: &Value| -> Result<Value, TemplateError> {
        let Some(a) = &attribute else {
            return Ok(item.clone());
        };
        let got = match (item, a) {
            (Value::Array(l), Value::Number(n)) => n.as_u64().and_then(|i| l.get(i as usize)),
            (Value::Object(m), Value::String(k)) => m.get(k),
            (Value::Object(m), Value::Number(n)) => m.get(&n.to_string()),
            _ => None,
        };
        got.cloned()
            .ok_or_else(|| TemplateError(format!("|sort: an item has no attribute {a}")))
    };
    let mut keyed = items
        .drain(..)
        .map(|i| key(&i).map(|k| (k, i)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut fault = None;
    let case_sensitive = flag(1);
    keyed.sort_by(|(x, _), (y, _)| {
        sort_order(x, y, case_sensitive).unwrap_or_else(|e| {
            fault.get_or_insert(e);
            std::cmp::Ordering::Equal
        })
    });
    if let Some(e) = fault {
        return Err(e);
    }
    if flag(0) {
        keyed.reverse();
    }
    Ok(V::from(Value::Array(
        keyed.into_iter().map(|(_, i)| i).collect(),
    )))
}

/// `dictsort(case_sensitive=False, by='key', reverse=False)` as jinja2's `do_dictsort`: a
/// mapping's `[key, value]` pairs, sorted by key or by value, stable.
fn dictsort_filter(v: V, args: &[V], kwargs: &[(&str, V)]) -> Result<V, TemplateError> {
    let slots = bind_args(
        "|dictsort",
        ["case_sensitive", "by", "reverse"],
        args,
        kwargs,
    )?;
    let VRef::J(Value::Object(m)) = v.view() else {
        return err(format!("|dictsort needs a mapping, not {v:?}"));
    };
    let by_value = match slots[1].map(V::view) {
        None => false,
        Some(VRef::J(Value::String(s))) if s == "key" => false,
        Some(VRef::J(Value::String(s))) if s == "value" => true,
        Some(other) => {
            return err(format!(
                "|dictsort: by is {other:?}, not \"key\" or \"value\""
            ));
        }
    };
    let case_sensitive = slots[0].is_some_and(V::truthy);
    let mut pairs: Vec<(String, Value)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let mut fault = None;
    pairs.sort_by(|(ka, va), (kb, vb)| {
        let order = if by_value {
            sort_order(va, vb, case_sensitive)
        } else {
            sort_order(
                &Value::String(ka.clone()),
                &Value::String(kb.clone()),
                case_sensitive,
            )
        };
        order.unwrap_or_else(|e| {
            fault.get_or_insert(e);
            std::cmp::Ordering::Equal
        })
    });
    if let Some(e) = fault {
        return Err(e);
    }
    if slots[2].is_some_and(V::truthy) {
        pairs.reverse();
    }
    Ok(V::from(Value::Array(
        pairs
            .into_iter()
            .map(|(k, v)| Value::Array(vec![Value::String(k), v]))
            .collect(),
    )))
}

fn to_str(v: &V) -> Result<String, TemplateError> {
    let mut s = String::new();
    v.render(&mut s)?;
    Ok(s)
}

/// The binary operator a comparison test is named for, by every name jinja2 gives it.
fn test_operator(name: &str) -> Option<BinOp> {
    Some(match name {
        "eq" | "equalto" | "==" => BinOp::Eq,
        "ne" | "!=" => BinOp::Ne,
        "lt" | "lessthan" | "<" => BinOp::Lt,
        "le" | "<=" => BinOp::Le,
        "gt" | "greaterthan" | ">" => BinOp::Gt,
        "ge" | ">=" => BinOp::Ge,
        "in" => BinOp::In,
        _ => return None,
    })
}

fn test(v: &V, name: &str, args: &[V]) -> Result<bool, TemplateError> {
    if let Some(op) = test_operator(name) {
        let [other] = args else {
            return err(format!(
                "`is {name}` takes one argument, got {}",
                args.len()
            ));
        };
        // The operator's own evaluation (`is in` is `v in other`), so one place defines it.
        return Ok(binop(v, op, other)?.truthy());
    }
    if name == "divisibleby" {
        let [num] = args else {
            return err(format!(
                "`is divisibleby` takes one argument, got {}",
                args.len()
            ));
        };
        return Ok(eq(&binop(v, BinOp::Mod, num)?, &V::from(Value::from(0))));
    }
    if name == "sameas" {
        let [other] = args else {
            return err(format!(
                "`is sameas` takes one argument, got {}",
                args.len()
            ));
        };
        // Identity, as Python's `is` on the values a template compares by it: the booleans and
        // `none`; a number, a string or a container is never the same object as another value.
        return Ok(matches!(
            (v.view(), other.view()),
            (VRef::J(Value::Bool(a)), VRef::J(Value::Bool(b))) if a == b
        ) || matches!(
            (v.view(), other.view()),
            (VRef::J(Value::Null), VRef::J(Value::Null))
        ));
    }
    if !args.is_empty() {
        return err(format!("`is {name}` takes no argument"));
    }
    Ok(match name {
        "defined" => !matches!(v, V::Undef),
        "undefined" => matches!(v, V::Undef),
        "none" => matches!(v.view(), VRef::J(Value::Null)),
        // Identity with the boolean, as jinja2's: `0 is false` is false.
        "true" => matches!(v.view(), VRef::J(Value::Bool(true))),
        "false" => matches!(v.view(), VRef::J(Value::Bool(false))),
        "string" => matches!(v.view(), VRef::J(Value::String(_))),
        // Python's `bool` is a `Number`.
        "number" => matches!(v.view(), VRef::J(Value::Number(_) | Value::Bool(_))),
        "boolean" => matches!(v.view(), VRef::J(Value::Bool(_))),
        "odd" | "even" => {
            let rem = binop(v, BinOp::Mod, &V::from(Value::from(2)))?;
            eq(&rem, &V::from(Value::from(i32::from(name == "odd"))))
        }
        "mapping" => matches!(v.view(), VRef::J(Value::Object(_))),
        // jinja2's `integer` is an `int` that is no boolean; its `float` is a number JSON spelled
        // with a fraction or an exponent.
        "integer" => matches!(v.view(), VRef::J(Value::Number(_))) && integer_text(v).is_some(),
        "float" => matches!(v.view(), VRef::J(Value::Number(n)) if n.is_f64()),
        // jinja2's Undefined has a length and items; a namespace has neither.
        "sequence" | "iterable" => matches!(
            v.view(),
            VRef::J(Value::Array(_) | Value::String(_) | Value::Object(_))
                | VRef::Range(_)
                | VRef::Undef
        ),
        other => return err(format!("unsupported test `is {other}`")),
    })
}

/// A number or a boolean as Python's `int`, when it is one.
fn py_int(v: &V) -> Option<i64> {
    v.as_json().and_then(py_int_json)
}

fn py_int_json(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64(),
        Value::Bool(b) => Some(i64::from(*b)),
        _ => None,
    }
}

fn num(v: &V) -> Option<f64> {
    v.as_json().and_then(num_json)
}

fn num_json(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => Some(float(n)),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

/// An integer's exact decimal digits, including Python's integer booleans.
fn integer_text(v: &V) -> Option<String> {
    v.as_json().and_then(integer_text_json)
}

fn integer_text_json(v: &Value) -> Option<String> {
    match v {
        Value::Bool(b) => Some(u8::from(*b).to_string()),
        Value::Number(n) => {
            let text = n.to_string();
            (!text.contains(['.', 'e', 'E'])).then_some(text)
        }
        _ => None,
    }
}

/// Numeric comparison without rounding an integer through `f64`.
fn numeric_cmp(a: &V, b: &V) -> Option<std::cmp::Ordering> {
    numeric_cmp_json(a.as_json()?, b.as_json()?)
}

fn numeric_cmp_json(a: &Value, b: &Value) -> Option<std::cmp::Ordering> {
    fn decimal_cmp(a: &str, b: &str) -> std::cmp::Ordering {
        let x = a.trim_start_matches('-').trim_start_matches('0');
        let y = b.trim_start_matches('-').trim_start_matches('0');
        let (neg_x, neg_y) = (
            a.starts_with('-') && !x.is_empty(),
            b.starts_with('-') && !y.is_empty(),
        );
        match (neg_x, neg_y) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => {
                let ord = x.len().cmp(&y.len()).then_with(|| x.cmp(y));
                if neg_x { ord.reverse() } else { ord }
            }
        }
    }
    if let Some((x, y)) = py_int_json(a).zip(py_int_json(b)) {
        return Some(x.cmp(&y));
    }
    match (integer_text_json(a), integer_text_json(b)) {
        (Some(x), Some(y)) => Some(decimal_cmp(&x, &y)),
        (Some(x), None) => {
            let y = num_json(b)?;
            if y.is_infinite() {
                return Some(if y.is_sign_positive() {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Greater
                });
            }
            let ord = decimal_cmp(&x, &format!("{:.0}", y.trunc()));
            Some(if ord.is_eq() {
                0.0f64.partial_cmp(&y.fract())?
            } else {
                ord
            })
        }
        (None, Some(_)) => numeric_cmp_json(b, a).map(std::cmp::Ordering::reverse),
        (None, None) => num_json(a)?.partial_cmp(&num_json(b)?),
    }
}

/// Python's `==` on JSON values: booleans are the integers 0 and 1, an int
/// equals a float of the same value, and lists and dicts compare by item
/// (a dict regardless of key order).
fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_) | Value::Bool(_), Value::Number(_) | Value::Bool(_)) => {
            numeric_cmp_json(a, b).is_some_and(std::cmp::Ordering::is_eq)
        }
        (Value::Array(p), Value::Array(q)) => {
            p.len() == q.len() && p.iter().zip(q).all(|(p, q)| json_eq(p, q))
        }
        (Value::Object(p), Value::Object(q)) => {
            p.len() == q.len()
                && p.iter()
                    .all(|(k, v)| q.get(k).is_some_and(|w| json_eq(v, w)))
        }
        _ => a == b,
    }
}

fn eq(a: &V, b: &V) -> bool {
    match (a.view(), b.view()) {
        (VRef::Undef, VRef::Undef) => true,
        (VRef::J(x), VRef::J(y)) => json_eq(x, y),
        // Two ranges are equal when they hold the same items.
        (VRef::Range(p), VRef::Range(q)) => {
            let n = p.len();
            n == q.len() && (n == 0 || p.start == q.start && (n == 1 || p.step == q.step))
        }
        (VRef::Ns(p), VRef::Ns(q)) => Rc::ptr_eq(p, q),
        _ => false,
    }
}

/// A float result, or the error Python raises where it has no float: a
/// result that is not finite is refused by name (JSON holds no infinity).
fn finite(f: f64) -> Result<Value, TemplateError> {
    if f.is_finite() {
        Ok(Value::from(f))
    } else {
        err(format!("arithmetic result {f} is not a finite number"))
    }
}

/// Python's float `divmod`: the floor quotient and the remainder with the
/// divisor's sign (CPython's `_float_div_mod`).
fn float_div_mod(a: f64, b: f64) -> (f64, f64) {
    let mut m = a % b;
    let mut d = (a - m) / b;
    if m == 0.0 {
        m = 0.0f64.copysign(b);
    } else if (b < 0.0) != (m < 0.0) {
        m += b;
        d -= 1.0;
    }
    let q = if d == 0.0 {
        0.0f64.copysign(a / b)
    } else {
        let f = d.floor();
        if d - f > 0.5 { f + 1.0 } else { f }
    };
    (q, m)
}

fn binop(l: &V, op: BinOp, r: &V) -> Result<V, TemplateError> {
    use BinOp::*;
    let int_pair = py_int(l).zip(py_int(r));
    let overflow = || TemplateError("integer overflow".into());
    if matches!(op, Add | Sub | Mul | FloorDiv | Mod)
        && int_pair.is_none()
        && integer_text(l).is_some()
        && integer_text(r).is_some()
    {
        return Err(overflow());
    }
    Ok(V::from(match op {
        Eq => Value::Bool(eq(l, r)),
        Ne => Value::Bool(!eq(l, r)),
        Lt | Le | Gt | Ge => {
            let ord = match (l.view(), r.view()) {
                (VRef::J(Value::String(a)), VRef::J(Value::String(b))) => a.cmp(b),
                _ => numeric_cmp(l, r)
                    .ok_or_else(|| TemplateError(format!("cannot compare {l:?} and {r:?}")))?,
            };
            Value::Bool(match op {
                Lt => ord.is_lt(),
                Le => ord.is_le(),
                Gt => ord.is_gt(),
                _ => ord.is_ge(),
            })
        }
        In | NotIn => {
            let found = match r.view() {
                VRef::J(Value::Array(a)) => l
                    .as_json()
                    .is_some_and(|lj| a.iter().any(|x| json_eq(lj, x))),
                VRef::J(Value::Object(o)) => {
                    matches!(l.view(), VRef::J(Value::String(k)) if o.contains_key(k))
                }
                VRef::J(Value::String(s)) => match l.view() {
                    VRef::J(Value::String(k)) => s.contains(k.as_str()),
                    other => {
                        return err(format!("`in` a string needs a string, not {other:?}"));
                    }
                },
                VRef::Range(g) => match py_int(l) {
                    Some(x) => {
                        let off = i128::from(x) - i128::from(g.start);
                        let step = i128::from(g.step);
                        off % step == 0 && usize::try_from(off / step).is_ok_and(|i| i < g.len())
                    }
                    None => l
                        .as_json()
                        .is_some_and(|lj| g.items().iter().any(|x| json_eq(lj, x))),
                },
                VRef::Undef => false,
                other => return err(format!("`in` on {other:?}")),
            };
            Value::Bool(found == (op == In))
        }
        Concat => {
            let mut joined = to_str(l)?;
            joined.push_str(&to_str(r)?);
            Value::String(joined)
        }
        Add => match (l.view(), r.view()) {
            (VRef::J(Value::String(a)), VRef::J(Value::String(b))) => {
                Value::String(format!("{a}{b}"))
            }
            (VRef::J(Value::Array(a)), VRef::J(Value::Array(b))) => {
                Value::Array(a.iter().chain(b).cloned().collect())
            }
            _ => match (int_pair, num(l), num(r)) {
                (Some((a, b)), _, _) => Value::from(a.checked_add(b).ok_or_else(overflow)?),
                (None, Some(a), Some(b)) => finite(a + b)?,
                _ => return err(format!("cannot add {l:?} and {r:?}")),
            },
        },
        Sub | Mul | Div | FloorDiv | Mod => {
            let zero = || TemplateError("division by zero".into());
            match (int_pair, op) {
                (Some((a, b)), Sub) => Value::from(a.checked_sub(b).ok_or_else(overflow)?),
                (Some((a, b)), Mul) => Value::from(a.checked_mul(b).ok_or_else(overflow)?),
                (Some((a, b)), FloorDiv | Mod) => {
                    if b == 0 {
                        return Err(zero());
                    }
                    // Truncating division, then Python's floor rounding: the
                    // remainder takes the divisor's sign.
                    let (q, m) = (
                        a.checked_div(b).ok_or_else(overflow)?,
                        a.checked_rem(b).ok_or_else(overflow)?,
                    );
                    let floor = m != 0 && (m < 0) != (b < 0);
                    Value::from(match (op, floor) {
                        (FloorDiv, true) => q - 1,
                        (FloorDiv, false) => q,
                        (_, true) => m + b,
                        _ => m,
                    })
                }
                _ => {
                    let (Some(a), Some(b)) = (num(l), num(r)) else {
                        return err(format!("arithmetic on {l:?} and {r:?}"));
                    };
                    if b == 0.0 && matches!(op, Div | FloorDiv | Mod) {
                        return Err(zero());
                    }
                    finite(match op {
                        Sub => a - b,
                        Mul => a * b,
                        Div => a / b,
                        FloorDiv => float_div_mod(a, b).0,
                        _ => float_div_mod(a, b).1,
                    })?
                }
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render(src: &str, vars: Value) -> String {
        let t = ChatTemplate::parse(src).expect("parses");
        let Value::Object(m) = vars else {
            panic!("vars")
        };
        t.render(&m).expect("renders")
    }

    #[test]
    fn whitespace_control_and_trim_blocks() {
        assert_eq!(
            render("a  {%- if true -%}  b  {%- endif -%}  c", json!({})),
            "abc"
        );
        assert_eq!(
            render("{% if true %}\nx\n{% endif %}\ny", json!({})),
            "x\ny"
        );
        assert_eq!(render("  {% if true %}x{% endif %}", json!({})), "x");
        assert_eq!(render("{{ 'a' }} {{ 'b' }}", json!({})), "a b");
    }

    /// `lstrip_blocks` after `trim_blocks`: the lexer is at a line start after a `{% %}` or `{# #}`
    /// that took its newline, so the indent before the next block tag or comment goes (any
    /// `str.isspace` character, not only space and tab); `+%}`/`+#}` keep that newline, a `+}}` is
    /// no closer, and a variable tag never strips.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn lstrip_blocks_strips_the_indent_after_a_trimmed_newline() {
        let bad = mismatches(&[
            (
                "{% set z = 1 %}\n        {% set a = 1 %}x",
                v(r#"{}"#),
                Ok("x"),
            ),
            (
                "<p>{%- if true %}\n</p>{%- endif %}\n        {% set h = 'k' %}\n<q>{{ h }}</q>",
                v(r#"{}"#),
                Ok("<p></p><q>k</q>"),
            ),
            ("{# c #}\n  {% set a = 1 %}x", v(r#"{}"#), Ok("x")),
            ("{% set z = 1 %}\n  {# c #}x", v(r#"{}"#), Ok("x")),
            (
                "{% set z = 1 %}\n  {% set y = 1 %}\n  {% set a = 1 %}x",
                v(r#"{}"#),
                Ok("x"),
            ),
            (
                "{% set z = 1 %}\n{% set y = 1 %}  {% set a = 1 %}x",
                v(r#"{}"#),
                Ok("  x"),
            ),
            ("{% set z = 1 %}\n  {{ 'v' }}", v(r#"{}"#), Ok("  v")),
            (
                "{% set z = 1 %}\n  {%+ set a = 1 %}x",
                v(r#"{}"#),
                Ok("  x"),
            ),
            ("{% set z = 1 %}\n  {%- set a = 1 %}x", v(r#"{}"#), Ok("x")),
            ("{% set z = 1 -%}\n  {% set a = 1 %}x", v(r#"{}"#), Ok("x")),
            (
                "{% set z = 1 %}\n\n  {% set a = 1 %}x",
                v(r#"{}"#),
                Ok("\nx"),
            ),
            (
                "{% set z = 1 %}\nq  {% set a = 1 %}x",
                v(r#"{}"#),
                Ok("q  x"),
            ),
            ("  {% set a = 1 %}x", v(r#"{}"#), Ok("x")),
            ("  {# c #}x", v(r#"{}"#), Ok("x")),
            ("{% set z = 1 +%}\ny", v(r#"{}"#), Ok("\ny")),
            (
                "{% set z = 1 +%}\n  {% set a = 1 %}x",
                v(r#"{}"#),
                Ok("\nx"),
            ),
            ("{# c +#}\ny", v(r#"{}"#), Ok("\ny")),
            ("{# c +#}\n  {% set a = 1 %}x", v(r#"{}"#), Ok("\nx")),
            (
                "{% set z = 1 %}\n\u{a0}\u{a0}{% set a = 1 %}x",
                v(r#"{}"#),
                Ok("x"),
            ),
            (
                "{% set z = 1 %}\nq\u{a0}{% set a = 1 %}x",
                v(r#"{}"#),
                Ok("q\u{a0}x"),
            ),
            ("a\n\u{c} {% set a = 1 %}x", v(r#"{}"#), Ok("a\nx")),
            ("a\n\u{3000}{# c #}x", v(r#"{}"#), Ok("a\nx")),
            ("{{ 1 +}}x", v(r#"{}"#), Err("expression ends early")),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    #[test]
    fn a_comment_ends_at_its_first_closer_whatever_it_quotes() {
        // The Nemotron 3 Nano template's comment, `{# Assistant message doesn't have tool calls. #}`,
        // holds one apostrophe.
        assert_eq!(render("a{# doesn't #}b", json!({})), "ab");
        assert_eq!(render("a{# 'x #}b", json!({})), "ab");
        assert_eq!(render("a{# \"#}b", json!({})), "ab");
        let source = "한🙂 '#}' x";
        assert_eq!(find_close(source, 0, "#}"), source.find("#}"));
        // Quotes still guard the closer of an expression.
        assert_eq!(render("{{ '}}' }}", json!({})), "}}");
    }

    // PIN(2026-10-15): the `#}` round leaves this loop. A comment's text holds no expression, so a
    // quote in it opens no string (Jinja2's lexer reads it as `(.*?)` up to the first closer);
    // `a_comment_ends_at_its_first_closer_whatever_it_quotes` holds that closer.
    #[test]
    fn tag_closers_scan_unicode_without_slicing_inside_a_character() {
        for close in ["}}", "%}"] {
            let source = format!("한🙂 '{close}' \"{close}\" \\\u{00e9}{close}");
            assert_eq!(find_close(&source, 0, close), Some(source.len() - 2));
        }
        for source in ["{{한", "{%🙂", "{#é", "{{\\한"] {
            let error = ChatTemplate::parse(source).err().expect("unclosed tag");
            assert!(error.0.contains("unclosed"), "{source}: {error}");
        }
        assert_eq!(render("{{ '한🙂' }}{# 한🙂 #}", json!({})), "한🙂");
    }

    #[test]
    fn scoping_namespace_loop_and_unpacking() {
        let src = "{%- set ns = namespace(n=0) -%}{%- set outer = 'o' -%}\
                   {%- for k, v in d.items() -%}{%- set outer = 'inner' -%}\
                   {%- set ns.n = ns.n + v -%}{{ loop.index0 }}{{ k }}{%- endfor -%}|{{ ns.n }}|{{ outer }}";
        assert_eq!(render(src, json!({"d": {"a": 1, "b": 2}})), "0a1b|3|o");
    }

    /// Captures use a local body frame, then bind the string in the surrounding
    /// frame. Namespace mutations, unlike plain assignments, cross that boundary.
    #[test]
    fn block_set_captures_output_and_preserves_scope() {
        for (src, want) in [
            (
                "before{% set x %}{{ 'é🙂' }}{% endset %}after[{{ x }}]",
                "beforeafter[é🙂]",
            ),
            (
                "{% set x %}{% endset %}{{ x is defined }}|{{ x is string }}|{{ x|length }}",
                "True|True|0",
            ),
            (
                "{% set x = 'outer' %}{% set x %}{{ x }}{% set x = 'inner' %}{{ x }}{% endset %}[{{ x }}]",
                "[outerinner]",
            ),
            (
                "{% set x = 'outer' %}{% set a %}{% set x = 'local' %}{% set b %}{{ x }}{% endset %}{{ b }}{% endset %}{{ a }}|{{ x }}|{{ b is defined }}",
                "local|outer|False",
            ),
            (
                "{% set x = 'outer' %}{% for i in [1,2] %}{% set x %}{{ i }}:{{ loop.index }}{% endset %}{{ x }};{% endfor %}{{ x }}",
                "1:1;2:2;outer",
            ),
            (
                "{% macro m(p) %}{% set x %}{{ p }}{% set p = 'local' %}{{ p }}{% endset %}{{ p }}[{{ x }}]{% endmacro %}{% set x %}{{ m('arg') }}{% endset %}{{ x }}|{{ p is defined }}",
                "arg[arglocal]|False",
            ),
            (
                "{% set ns = namespace(n=0) %}{% set ns.text %}{% set ns.n = 2 %}{% set ns = namespace(n=7) %}{{ ns.n }}{% endset %}{{ ns.n }}:{{ ns.text }}",
                "2:7",
            ),
            (
                "{% set ns = namespace() %}{% for i in [1,2] %}{% set ns.text %}{{ i }}{% endset %}{% endfor %}{{ ns.text }}",
                "2",
            ),
            (
                "{% if true %}{% set x %}yes{% endset %}{% endif %}{{ x }}",
                "yes",
            ),
            (
                "a  {%- set x -%}  b {{ 'c' }}  {%- endset -%} d[{{ x }}]",
                "ad[b c]",
            ),
            (
                "{% set x %}\n  body\n  {% endset %}\n[{{ x }}]",
                "[  body\n]",
            ),
            (
                "{% set x %}{{ '</think>\\x00é<think>'|replace('\\x00','')|replace('<think>','')|replace('</think>','') }}{% endset %}{{ x }}",
                "é",
            ),
        ] {
            assert_eq!(render(src, json!({})), want, "{src}");
        }
    }

    #[test]
    fn block_set_preserves_loop_control_and_refusals() {
        for (src, want) in [
            (
                "{% set ns = namespace(text='old', n=0) %}{% for i in [1,2] %}A{% set ns.text %}discard{% set ns.n = i %}{% break %}{% endset %}B{% endfor %}{{ ns.text }}:{{ ns.n }}",
                "Aold:1",
            ),
            (
                "{% set ns = namespace(text='old') %}{% for i in [1,2] %}{{ i }}{% set ns.text %}{% if i == 1 %}{% continue %}{% endif %}new{% endset %}!{% endfor %}{{ ns.text }}",
                "12!new",
            ),
            (
                "{% set x %}{% for i in [1,2,3] %}{% if i == 2 %}{% break %}{% endif %}{{ i }}{% endfor %}done{% endset %}{{ x }}",
                "1done",
            ),
        ] {
            assert_eq!(render(src, json!({})), want, "{src}");
        }
        let t = ChatTemplate::parse(
            "outside{% set x %}inside{% set y %}{{ raise_exception('capture refused') }}{% endset %}{% endset %}",
        ).expect("parses");
        let e = t
            .render(&Map::new())
            .expect_err("capture must propagate refusal");
        assert_eq!(e.refusal(), Some("capture refused"));
        assert!(render_err("{% set x %}{{ 1 / 0 }}{% endset %}", json!({}),).contains("zero"));
        assert!(
            render_err("{% set obj.text %}body{% endset %}", json!({"obj": {}}),)
                .contains("not a namespace")
        );
    }

    #[test]
    fn block_set_rejects_malformed_and_unsupported_syntax() {
        for (src, want) in [
            ("{% set x %}body", "missing {% endset %}"),
            ("{% endset %}", "unsupported tag"),
            ("{% set x %}{% endfor %}", "unsupported tag"),
            ("{% set x %}{% endset x %}", "endset takes nothing"),
            ("{% set x %}{% endset = 1 %}", "endset takes nothing"),
            ("{% set %}body{% endset %}", "expected a name"),
            ("{% set 1 %}body{% endset %}", "expected a name"),
            ("{% set true %}body{% endset %}", "invalid set target"),
            ("{% set None %}body{% endset %}", "invalid set target"),
            ("{% set a,b %}body{% endset %}", "trailing"),
            ("{% set ns.a.b %}body{% endset %}", "trailing"),
            ("{% set ns['a'] %}body{% endset %}", "trailing"),
            ("{% set x | trim %}body{% endset %}", "filters on block set"),
            (
                "{% set x %}{% macro m() %}body{% endmacro %}{% endset %}",
                "macro inside a block set capture",
            ),
            ("{% set x %}{% break %}{% endset %}", "outside a for loop"),
        ] {
            let e = ChatTemplate::parse(src).err().expect("must refuse");
            assert!(e.0.contains(want), "{src}: {e}");
        }
        let captures = |n| format!("{}x{}", "{% set x %}".repeat(n), "{% endset %}".repeat(n));
        parse_on_small_stack(captures(63)).expect("64 blocks parse");
        assert!(
            parse_on_small_stack(captures(64))
                .expect_err("65 blocks")
                .contains("template nesting deeper than 64")
        );
    }

    /// Replacement follows Python string conversion and counts non-overlapping
    /// matches, including empty matches at Unicode character boundaries.
    #[test]
    fn replace_converts_strings_and_honors_count() {
        for (src, want) in [
            ("{{ 'aaaaa'|replace('aa','X') }}", "XXa"),
            ("{{ 'aaaaa'|replace('aa','X',1) }}", "Xaaa"),
            ("{{ 'aaaaa'|replace('aa','X',0) }}", "aaaaa"),
            ("{{ 'aaaaa'|replace('aa','X',-2) }}", "XXa"),
            ("{{ 'aaaaa'|replace('aa','X',none) }}", "XXa"),
            ("{{ 'aaaaa'|replace('aa','X',true) }}", "Xaaa"),
            ("{{ 'aaaaa'|replace('aa','X',false) }}", "aaaaa"),
            ("{{ 'abc'|replace('missing','x') }}", "abc"),
            ("{{ 'abc'|replace('b','b') }}", "abc"),
            ("{{ 'é🙂é'|replace('é','界',count=1) }}", "界🙂é"),
            ("{{ 'é🙂'|replace('','-') }}", "-é-🙂-"),
            ("{{ 'é🙂'|replace('','-',2) }}", "-é-🙂"),
            ("{{ 'é🙂'|replace('','-',0) }}", "é🙂"),
            ("{{ ''|replace('','x') }}", "x"),
            ("{{ 'x'|replace('','') }}", "x"),
            ("{{ 'é🙂'|replace('','-',9223372036854775807) }}", "-é-🙂-"),
            ("{{ 'a\\x00a'|replace('\\x00','') }}", "aa"),
            ("{{ 121|replace(1,none) }}", "None2None"),
            ("{{ true|replace(true,false) }}", "False"),
            ("{{ ['a']|replace('a','b') }}", "['b']"),
            ("{{ u|replace('','x') }}", "x"),
            ("{{ 'ab'|replace(u,'-') }}", "-a-b-"),
            ("{{ 'aba'|replace('a',u) }}", "b"),
            ("{{ 'aba'|replace(new='X',count=1,old='a') }}", "Xba"),
            ("{{ 'aba'|replace('a',new='X',count=1) }}", "Xba"),
        ] {
            assert_eq!(render(src, json!({})), want, "{src}");
        }
    }

    #[test]
    fn replace_refuses_invalid_arguments() {
        for (src, want) in [
            ("{{ 'a'|replace }}", "requires old"),
            ("{{ 'a'|replace('a') }}", "requires new"),
            ("{{ 'a'|replace(new='b') }}", "requires old"),
            ("{{ 'a'|replace('a','b',other=1) }}", "no argument other"),
            ("{{ 'a'|replace('a','b',old='c') }}", "old given twice"),
            ("{{ 'a'|replace('a','b',new='c') }}", "new given twice"),
            ("{{ 'a'|replace('a','b',1,count=2) }}", "count given twice"),
            ("{{ 'a'|replace(old='a',old='b',new='c') }}", "given twice"),
            (
                "{{ 'a'|replace(old='a','b') }}",
                "positional argument after keyword",
            ),
            ("{{ 'a'|replace('a','b','1') }}", "count must be an integer"),
            ("{{ 'a'|replace('a','b',1.0) }}", "count must be an integer"),
            ("{{ 'a'|replace('a','b',u) }}", "count must be an integer"),
            ("{{ 'a'|replace('a','b',[]) }}", "count must be an integer"),
        ] {
            let e = ChatTemplate::parse(src)
                .and_then(|t| t.render(&Map::new()))
                .expect_err("must refuse");
            assert!(e.0.contains(want), "{src}: {e}");
        }
    }

    #[test]
    fn keyword_callees_refuse_excess_positional_arguments() {
        for (src, callee) in [
            ("{{ 'a'|replace('a','b',1,2) }}", "|replace"),
            ("{{ u|default(1, true, 2) }}", "|default"),
            ("{{ 'a'.split(',', 1, 2) }}", "split()"),
        ] {
            let e = ChatTemplate::parse(src)
                .and_then(|t| t.render(&Map::new()))
                .expect_err("excess arguments must not produce output");
            assert!(e.0.contains(callee), "{src}: {e}");
        }
    }

    #[test]
    fn a_tuple_reads_as_a_list_on_the_right_of_in_only() {
        let src = "{{ 'a' in ('a', 'b') }}{{ 'c' not in ('a', 'b',) }}{{ 'a' in ('a') }}";
        assert_eq!(render(src, json!({})), "TrueTrueTrue");
        let Err(e) = ChatTemplate::parse("{{ ('a', 'b') }}") else {
            panic!("a tuple outside `in` parses")
        };
        assert!(e.0.contains("tuple literal"), "{e:?}");
    }

    #[test]
    fn items_and_safe_are_jinja2s() {
        let src = "{%- for k, v in d|items %}{{ k }}={{ v }};{% endfor %}|{{ u|items|length }}";
        assert_eq!(render(src, json!({"d": {"b": 1, "a": 2}})), "b=1;a=2;|0");
        let t = ChatTemplate::parse("{{ 's'|items }}").expect("parses");
        let e = t.render(&Map::new()).expect_err("items of a string");
        assert!(e.0.contains("|items needs a mapping"), "{e:?}");
        assert_eq!(
            render("{{ d|tojson|safe }}|{{ d|safe }}", json!({"d": {"a": 1}})),
            "{\"a\": 1}|{'a': 1}"
        );
    }

    #[test]
    fn default_is_jinja2s() {
        let src = "{{ u|default('d') }}|{{ x|default('d') }}|{{ e|default('d') }}|\
                   {{ e|default('d', true) }}|{{ u|default }}|{{ e|default(boolean=true, default_value='k') }}";
        assert_eq!(render(src, json!({"x": "v", "e": ""})), "d|v||d||k");
        for (src, want) in [
            ("{{ u|default(other=1) }}", "no argument other"),
            (
                "{{ u|default(1, boolean=true, default_value=2) }}",
                "given twice",
            ),
            ("{{ u|default(1, 'yes') }}", "not a bool"),
        ] {
            let t = ChatTemplate::parse(src).expect("parses");
            let e = t.render(&Map::new()).expect_err(src);
            assert!(e.0.contains(want), "{src}: {e:?}");
        }
    }

    const V41: &str = include_str!("../../serve/tests/fixtures/v41-chat-template.jinja");
    const BOS: &str = "<｜begin▁of▁sentence｜>";

    fn v41(vars: Value) -> String {
        let mut vars = vars;
        vars["bos_token"] = json!(BOS);
        render(V41, vars)
    }

    /// Hand trace of the V4.1 template (thinking off, drop_thinking on): the system
    /// text follows the BOS bare, a user turn opens with `<｜User｜>`, an assistant
    /// turn is `<｜Assistant｜></think>` + content + `<｜end▁of▁sentence｜>`, and the
    /// generation prompt is `<｜Assistant｜></think>`.
    #[test]
    fn v41_three_messages_by_hand() {
        let msgs = json!([
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Hi there"},
            {"role": "assistant", "content": "Hello!"},
        ]);
        assert_eq!(
            v41(json!({"messages": msgs, "add_generation_prompt": false})),
            "<｜begin▁of▁sentence｜>You are terse.<｜User｜>Hi there<｜Assistant｜></think>Hello!<｜end▁of▁sentence｜>"
        );
        let msgs = json!([
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Hi there"},
        ]);
        assert_eq!(
            v41(json!({"messages": msgs, "add_generation_prompt": true})),
            "<｜begin▁of▁sentence｜>You are terse.<｜User｜>Hi there<｜Assistant｜></think>"
        );
    }

    /// Thinking on: an assistant turn before the last user turn keeps only `</think>`
    /// (drop_thinking), and the generation prompt opens `<think>`.
    #[test]
    fn v41_thinking_by_hand() {
        let msgs = json!([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b", "reasoning_content": "r"},
            {"role": "user", "content": "c"},
        ]);
        assert_eq!(
            v41(json!({"messages": msgs, "add_generation_prompt": true, "enable_thinking": true})),
            "<｜begin▁of▁sentence｜><｜User｜>a<｜Assistant｜></think>b<｜end▁of▁sentence｜><｜User｜>c<｜Assistant｜><think>"
        );
    }

    /// The tool branches: schemas through `tojson`, call arguments through
    /// `from_json` and `.items()` (keys in the arguments' order, as jinja2 with
    /// `from_json` as `json.loads`), results as `<tool_result>`.
    #[test]
    fn v41_tools_by_hand() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
        let msgs = json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "f", "arguments": "{\"x\": 1, \"s\": \"v\"}"}}
            ]},
            {"role": "tool", "content": "42"},
        ]);
        let out = v41(json!({"messages": msgs, "tools": tools, "add_generation_prompt": true}));
        assert!(
            out.starts_with("<｜begin▁of▁sentence｜>## Tools\n\nYou have access to a set of tools"),
            "{out}"
        );
        assert!(out.contains("### Available Tool Schemas\n\n{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}\n\nYou MUST strictly follow"), "{out}");
        assert!(
            out.ends_with(
                "<｜User｜>q<｜Assistant｜></think>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n\
                 <｜DSML｜parameter name=\"x\" string=\"false\">1</｜DSML｜parameter>\n\
                 <｜DSML｜parameter name=\"s\" string=\"true\">v</｜DSML｜parameter>\n\
                 </｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>\
                 <｜User｜><tool_result>42</tool_result><｜Assistant｜></think>"
            ),
            "{out}"
        );
    }

    #[test]
    fn tests_filters_and_precedence() {
        let src = "{{ not x is defined }}{{ (m['c'] or 'dflt') }}{{ [1,2] | tojson }}\
                   {{ ('{\"q\": 1}' | from_json)['q'] + 1 }}{{ 'yes' if s is string else 'no' }}";
        assert_eq!(
            render(src, json!({"m": {"c": null}, "s": "t"})),
            "Truedflt[1, 2]2yes"
        );
    }

    fn render_err(src: &str, vars: Value) -> String {
        let t = ChatTemplate::parse(src).expect("parses");
        let Value::Object(m) = vars else {
            panic!("vars")
        };
        t.render(&m).expect_err("a render error").to_string()
    }

    /// Python's slice rules, each pair as jinja2 renders it: omitted and
    /// negative bounds, a step either way, bounds clamped past either end,
    /// `none` as an omitted part, strings by character.
    #[test]
    fn slices_follow_python() {
        let vars = json!({"a": [1, 2, 3, 4, 5], "s": "héllo", "n": null});
        for (src, want) in [
            ("{{ a[::-1] | tojson }}", "[5, 4, 3, 2, 1]"),
            ("{{ a[1:-1] | tojson }}", "[2, 3, 4]"),
            ("{{ a[::2] | tojson }}", "[1, 3, 5]"),
            ("{{ a[-2:] | tojson }}", "[4, 5]"),
            ("{{ a[:-1] | tojson }}", "[1, 2, 3, 4]"),
            ("{{ a[4:1:-2] | tojson }}", "[5, 3]"),
            ("{{ a[10:] | tojson }}", "[]"),
            ("{{ a[-10:2] | tojson }}", "[1, 2]"),
            ("{{ a[:10:-1] | tojson }}", "[]"),
            ("{{ a[::-2] | tojson }}", "[5, 3, 1]"),
            ("{{ a[1:4:2] | tojson }}", "[2, 4]"),
            ("{{ a[none:2] | tojson }}", "[1, 2]"),
            ("{{ a[n:n:n] | tojson }}", "[1, 2, 3, 4, 5]"),
            ("{{ a[-1:-6:-1] | tojson }}", "[5, 4, 3, 2, 1]"),
            ("{{ a[-1::-3] | tojson }}", "[5, 2]"),
            ("{{ a[3:-1:-1] | tojson }}", "[]"),
            ("{{ a[-10::-1] | tojson }}", "[]"),
            ("{{ a[:-7:-1] | tojson }}", "[5, 4, 3, 2, 1]"),
            ("{{ a[2::-1] | tojson }}", "[3, 2, 1]"),
            ("{{ a[1 + 1:] | tojson }}", "[3, 4, 5]"),
            ("{{ s[::-1] }}", "olléh"),
            ("{{ s[1:3] }}", "él"),
            ("{{ s[-3:] }}", "llo"),
            ("{{ s[:] }}", "héllo"),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        for src in ["{{ a[::0] }}", "{{ s[::0] }}"] {
            let e = render_err(src, vars.clone());
            assert!(e.contains("slice step cannot be zero"), "{src}: {e}");
        }
    }

    /// `split` and `strip` with a character set, as Python's `str` methods,
    /// and the `true`/`false` tests (identity with the boolean, not truth),
    /// each as jinja2 renders it.
    #[test]
    fn split_strip_and_boolean_tests_follow_python() {
        let vars = json!({"t": "\n\n  x \n", "f": false, "z": 0, "n": null, "u": true});
        for (src, want) in [
            (
                "{{ 'a,b,,c'.split(',') | tojson }}",
                r#"["a", "b", "", "c"]"#,
            ),
            ("{{ ' a  b '.split() | tojson }}", r#"["a", "b"]"#),
            ("{{ 'a,b,c'.split(',', 1) | tojson }}", r#"["a", "b,c"]"#),
            ("{{ '</think>x'.split('</think>')[-1] }}", "x"),
            ("{{ 'abc'.split('abc') | tojson }}", r#"["", ""]"#),
            ("{{ ''.split(',') | tojson }}", r#"[""]"#),
            ("{{ ''.split() | tojson }}", "[]"),
            ("[{{ t.lstrip('\\n') }}]", "[  x \n]"),
            ("[{{ t.rstrip('\\n') }}]", "[\n\n  x ]"),
            ("[{{ t.strip('\\n') }}]", "[  x ]"),
            ("[{{ 'xxaxx'.strip('x') }}]", "[a]"),
            ("[{{ '  a  '.strip() }}]", "[a]"),
            ("[{{ ' \\ta\\n'.lstrip() }}]", "[a\n]"),
            (
                "{{ f is false }}{{ z is false }}{{ n is false }}{{ u is true }}{{ 1 is true }}{{ f is not false }}",
                "TrueFalseFalseTrueFalseFalse",
            ),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        let e = render_err("{{ 'a'.split('') }}", vars);
        assert!(e.contains("empty separator"), "{e}");
    }

    /// `is sameas` takes its argument as jinja2 reads one: the primary that follows the name, or a
    /// parenthesised one, by identity with the booleans and `none`; a word that continues the
    /// expression (`else`, `and`, `or`) opens no argument, and a test with no argument refuses
    /// one. Each expected string is jinja2 3.1.6's render in the HF environment.
    #[test]
    fn sameas_takes_its_argument_as_jinja2_reads_it() {
        let vars =
            json!({"f": false, "t": true, "z": 0, "n": null, "d": {"k": false}, "l": [false]});
        for (src, want) in [
            (
                "{{ f is sameas false }}{{ f is not sameas false }}{{ z is sameas false }}{{ t is sameas false }}",
                "TrueFalseFalseFalse",
            ),
            (
                "{{ n is sameas none }}{{ f is sameas none }}{{ n is sameas (none) }}{{ f is sameas(false) }}",
                "TrueFalseTrueTrue",
            ),
            (
                "{{ d.k is sameas false }}{{ l[0] is sameas false }}{{ f is sameas d.k }}{{ f is sameas l[0] }}",
                "TrueTrueTrueTrue",
            ),
            (
                "{{ 'a' if f is sameas false else 'b' }}{{ f is sameas false and t is sameas true }}{{ f is sameas false or z }}",
                "aTrueTrue",
            ),
            (
                "{% for m in [1] %}{% set x = f is sameas false %}{{ x }}{% endfor %}",
                "True",
            ),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        let e = render_err("{{ f is defined(1) }}", vars.clone());
        assert!(e.contains("takes no argument"), "{e}");
        let e = render_err("{{ f is sameas }}", vars);
        assert!(e.contains("takes one argument"), "{e}");
    }

    /// `join(d)` as jinja2 renders it: the `str()` of each item between the separator, which is
    /// empty when none is given; undefined joins to nothing. Each expected string is jinja2
    /// 3.1.6's render in the HF environment.
    #[test]
    fn join_follows_jinja2() {
        let vars =
            json!({"l": ["a", 1, true, null, 2.5], "e": [], "d": {"x": 1, "y": 2}, "s": "abc"});
        for (src, want) in [
            ("{{ l | join(', ') }}", "a, 1, True, None, 2.5"),
            ("{{ l | join }}", "a1TrueNone2.5"),
            (
                "{{ e | join('-') }}|{{ d | join('/') }}|{{ s | join('.') }}",
                "|x/y|a.b.c",
            ),
            (
                "{{ missing | join(',') }}|{{ l | join(d='+') }}",
                "|a+1+True+None+2.5",
            ),
            ("{{ 'p ' ~ l | join(',') ~ ' q' }}", "p a,1,True,None,2.5 q"),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        let e = render_err("{{ 3 | join(',') }}", vars);
        assert!(e.contains("|join needs"), "{e}");
        // A range joins as the list of its integers.
        assert_eq!(render("{{ range(3) | join(',') }}", json!({})), "0,1,2");
    }

    /// `select` and `reject` as jinja2 renders them: the items a test passes (fails) or, with no
    /// test, the truthy (falsy) ones; a mapping walks as its keys, a string as its characters, a
    /// range as its integers. The first five are the examples of jinja2's documentation, the last
    /// is Qwen3-Coder's tool header. Each expected string is jinja2 3.1.6's render in the HF
    /// environment.
    #[test]
    fn select_and_reject_follow_jinja2() {
        let vars = json!({
            "numbers": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "strings": ["mystring", "other", "mystring"],
            "d": {"type": 1, "description": 2, "pattern": 3, "x": 4},
        });
        for (src, want) in [
            ("{{ numbers|select('odd')|join(',') }}", "1,3,5,7,9,11"),
            (
                "{{ numbers|select('divisibleby', 3)|join(',') }}",
                "3,6,9,12",
            ),
            ("{{ numbers|select('lessthan', 5)|join(',') }}", "1,2,3,4"),
            (
                "{{ strings|select('equalto', 'mystring')|join(',') }}",
                "mystring,mystring",
            ),
            ("{{ numbers|reject('odd')|join(',') }}", "2,4,6,8,10,12"),
            (
                "{{ [0, 1, '', 'a', none, [], [0], {}, 0.0, 2.5]|select|join('|') }}",
                "1|a|[0]|2.5",
            ),
            (
                "{{ [0, 1, '', 'a', none, [], [0], {}, 0.0, 2.5]|reject|join('|') }}",
                "0||None|[]|{}|0.0",
            ),
            ("{{ ['a','b','c']|reject('in', ['b'])|join(',') }}", "a,c"),
            // The walks of a mapping, a string and a range, and the arguments a test takes.
            ("{{ d|select('in', ['type'])|join(',') }}", "type"),
            ("{{ 'abc'|select('in', 'abcd')|join('') }}", "abc"),
            ("{{ ['a','b']|select('in', 'abc')|join(',') }}", "a,b"),
            ("{{ range(5)|select('odd')|join(',') }}", "1,3"),
            (
                "{{ [1, 2.0, true, 'x']|select('number')|join(',') }}",
                "1,2.0,True",
            ),
            ("{{ [1,2,3]|select('divisibleby', 2.0)|join(',') }}", "2"),
            // A comparison named as a string.
            ("{{ ['x','y']|select('==', 'x')|join(',') }}", "x"),
            ("{{ ['x','y']|select('!=', 'x')|join(',') }}", "y"),
            ("{{ [1,2,3]|select('>=', 2)|join(',') }}", "2,3"),
            ("{{ [1,2,3]|select('eq', 2.0)|join(',') }}", "2"),
            // Qwen3-Coder's header: a schema's keys the template does not render itself.
            (
                "{{ d.keys()|reject('in', ['type','description'])|join(',') }}",
                "pattern,x",
            ),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
    }

    /// `selectattr` and `rejectattr` as jinja2 renders them: the attribute (a dotted path, or an
    /// integer or digit-string position) of each item goes through the test; an item without it
    /// hands the test an undefined value, which `defined` and `none` tell apart. The first four
    /// are the examples of jinja2's documentation. Each expected string is jinja2 3.1.6's render
    /// in the HF environment.
    #[test]
    fn selectattr_and_rejectattr_follow_jinja2() {
        let vars = json!({
            "users": [
                {"n": "a", "is_active": true, "email": null, "p": {"q": 2}},
                {"n": "b", "is_active": false, "email": "b@x", "p": {"q": 3}},
                {"n": "c", "p": {"r": 2}},
            ],
            "pairs": [[1, 2], [3]],
        });
        for (src, want) in [
            (
                "{% for u in users|selectattr('is_active') %}{{ u.n }},{% endfor %}",
                "a,",
            ),
            (
                "{% for u in users|selectattr('email', 'none') %}{{ u.n }},{% endfor %}",
                "a,",
            ),
            (
                "{% for u in users|rejectattr('is_active') %}{{ u.n }},{% endfor %}",
                "b,c,",
            ),
            (
                "{% for u in users|rejectattr('email', 'none') %}{{ u.n }},{% endfor %}",
                "b,c,",
            ),
            (
                "{% for u in users|selectattr('email', 'defined') %}{{ u.n }},{% endfor %}",
                "a,b,",
            ),
            (
                "{% for u in users|selectattr('p.q', 'equalto', 2) %}{{ u.n }},{% endfor %}",
                "a,",
            ),
            (
                "{% for u in users|rejectattr('p.q', 'equalto', 2) %}{{ u.n }},{% endfor %}",
                "b,c,",
            ),
            ("{{ pairs|selectattr(0, 'ge', 3)|join(',') }}", "[3]"),
            ("{{ pairs|selectattr('0', 'ge', 3)|join(',') }}", "[3]"),
            (
                "{{ ['Seoul', 'Busan']|rejectattr('x')|join(',') }}",
                "Seoul,Busan",
            ),
            (
                "{{ [{'x': 1}, {'y': 2}]|selectattr('x', 'none')|join(',') }}",
                "",
            ),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
    }

    /// What the four filters refuse, by name: where jinja2 raises (an unknown test, a test given
    /// the wrong arguments, values the test cannot compare, an attribute read of an undefined
    /// value) and the inputs it lets through silently, which would be an empty result here: an
    /// undefined value, and a falsy value that is no sequence.
    #[test]
    fn select_and_reject_name_their_refusals() {
        let vars = json!({"users": [{"n": "a"}, {"p": {"q": 2}}]});
        for (src, named) in [
            (
                "{{ [1]|select('nosuch')|join }}",
                "unsupported test `is nosuch`",
            ),
            (
                "{{ [1]|select(none)|join }}",
                "|select: the test name must be a string",
            ),
            (
                "{{ [1]|selectattr('n', 3)|join }}",
                "|selectattr: the test name must be a string",
            ),
            (
                "{{ [1]|select('divisibleby')|join }}",
                "`is divisibleby` takes one argument",
            ),
            (
                "{{ [1]|select('divisibleby', 0)|join }}",
                "division by zero",
            ),
            (
                "{{ [1]|select('odd', 1)|join }}",
                "`is odd` takes no argument",
            ),
            (
                "{{ [1]|select('equalto')|join }}",
                "`is equalto` takes one argument",
            ),
            (
                "{{ [1]|select('equalto', 1, 2)|join }}",
                "`is equalto` takes one argument",
            ),
            (
                "{{ [1]|select('equalto', other=1)|join }}",
                "|select takes no keyword arguments",
            ),
            ("{{ [1,2]|select('lessthan', 'a')|join }}", "cannot compare"),
            ("{{ ['a']|select('odd')|join }}", "arithmetic on"),
            (
                "{{ ['a', 1]|select('in', 'abc')|join }}",
                "`in` a string needs a string",
            ),
            ("{{ [1]|select('in', 5)|join }}", "`in` on"),
            (
                "{{ [1]|selectattr|join }}",
                "|selectattr needs an attribute name",
            ),
            (
                "{{ [1]|selectattr(none)|join }}",
                "|selectattr: the attribute must be a string or an integer",
            ),
            (
                "{{ users|selectattr('p.q', 'equalto', 2)|join }}",
                "|selectattr: attribute `p.q` reads `q` of an undefined `p`",
            ),
            (
                "{{ 5|select('odd')|join }}",
                "|select needs a list, a mapping, a string or a range, not",
            ),
            ("{{ none|reject('odd')|join }}", "|reject needs a list"),
            (
                "{{ false|selectattr('x')|join }}",
                "|selectattr needs a list",
            ),
            (
                "{{ missing|rejectattr('x')|join }}",
                "|rejectattr needs a list",
            ),
        ] {
            let e = render_err(src, vars.clone());
            assert!(e.contains(named), "{src}: {e}");
        }
    }

    /// The tests jinja2 builds on the comparison operators, by every name it gives them (`is in`
    /// is the operator `in`), and `odd`, `even` and `divisibleby`. The operators' own evaluation
    /// is the one owner, so values the operator refuses are refused here. Each expected string is
    /// jinja2 3.1.6's render in the HF environment.
    #[test]
    fn comparison_and_arithmetic_tests_follow_jinja2() {
        assert_eq!(
            render(
                "{{ 'a' is in(['a']) }}{{ 3 is not in([1, 2]) }}{{ 3 is lessthan 5 }}{{ 3 is lt(2) }}\
                 {{ 4 is even }}{{ 3 is odd }}{{ 6 is divisibleby 3 }}{{ 'a' is eq 'a' }}{{ 2 is ne 3 }}\
                 {{ 2 is ge 2 }}{{ 2 is gt 2 }}{{ 2 is le 2 }}{{ 2 is greaterthan 1 }}{{ 2 is equalto 2 }}",
                json!({})
            ),
            "TrueTrueTrueFalseTrueTrueTrueTrueTrueTrueFalseTrueTrueTrue"
        );
        assert_eq!(
            render(
                "{{ [1.0, 2.0, 3.5]|select('odd')|join(',') }}|{{ [true, false]|select('odd')|join(',') }}",
                json!({})
            ),
            "1.0|True"
        );
        for (src, named) in [
            ("{{ 3 is in 5 }}", "`in` on"),
            ("{{ 3 is odd(1) }}", "`is odd` takes no argument"),
            ("{{ 3 is eq }}", "`is eq` takes one argument"),
            ("{{ 3 is lt('a') }}", "cannot compare"),
            ("{{ 3 is divisibleby 0 }}", "division by zero"),
        ] {
            let e = render_err(src, json!({}));
            assert!(e.contains(named), "{src}: {e}");
        }
    }

    /// Macros as jinja2 runs them: the body sees its arguments and the top
    /// level as it is at the call (a later `set` included), never the
    /// caller's loop names; an argument not given is its default or
    /// undefined; the value is the body's output, usable with `+`, `==` and
    /// as a condition; `break` and `continue` leave only their own loop. Each
    /// expected string is jinja2 3.1.2's render in the HF environment.
    #[test]
    fn macros_and_loop_controls_follow_jinja2() {
        for (src, want) in [
            (
                "{% set y = 1 %}{% macro m() %}{{ y }}{% endmacro %}{% set y = 2 %}{{ m() }}",
                "2",
            ),
            (
                "{% macro m(a, b) %}[{{ a }}|{{ b }}|{{ b is defined }}]{% endmacro %}{{ m(1) }}",
                "[1||False]",
            ),
            (
                "{% macro m(a, b='d') %}{{ a }}{{ b }}{% endmacro %}{{ m(b=2, a=1) }}{{ m(1) }}",
                "121d",
            ),
            (
                "{% macro m() %}[{{ i }}]{% endmacro %}{% for i in [1] %}{{ m() }}{% endfor %}",
                "[]",
            ),
            (
                "{% macro m() %}x{% endmacro %}{{ (m() + '\\n') | tojson }}{{ m() == 'x' }}",
                "\"x\\n\"True",
            ),
            (
                "{% macro m() %}{% set q = 1 %}{% endmacro %}{{ m() }}[{{ q is defined }}]",
                "[False]",
            ),
            (
                "{% macro m() %}{{ m2() }}{% endmacro %}{% macro m2() %}two{% endmacro %}{{ m() }}",
                "two",
            ),
            (
                "{% if true %}{% set z = 3 %}{% endif %}{% macro m() %}{{ z }}{% endmacro %}{{ m() }}",
                "3",
            ),
            (
                "{% macro e(x) %}{% if x %}1{% endif %}{% endmacro %}\
                 {% if e(0) %}a{% endif %}{% if e(1) %}b{% endif %}",
                "b",
            ),
            (
                "{% for i in [1, 2, 3] %}{% if i == 2 %}{% break %}{% endif %}{{ i }}{% endfor %}",
                "1",
            ),
            (
                "{% for i in [1, 2, 3] %}{% if i == 2 %}{% continue %}{% endif %}{{ i }}{% endfor %}",
                "13",
            ),
            (
                "{% for i in [1, 2] %}{% for j in [1, 2] %}{% break %}{% endfor %}{{ i }}{% endfor %}",
                "12",
            ),
            (
                "{% macro m() %}{% for j in [1, 2] %}{% if j == 1 %}{% break %}{% endif %}\
                 {% endfor %}ok{% endmacro %}{{ m() }}",
                "ok",
            ),
            (
                "{% for m in [1, 2] %}{% if m == 1 %}{% set r = 'R' %}{% endif %}\
                 {{ r is defined }}{% endfor %}",
                "TrueFalse",
            ),
        ] {
            assert_eq!(render(src, json!({})), want, "{src}");
        }
    }

    /// What jinja2 runs and this engine cannot match is refused by name.
    #[test]
    fn unsupported_macro_uses_are_named_errors() {
        for (src, want) in [
            (
                "{% for i in [1] %}{% macro m() %}{% endmacro %}{% endfor %}",
                "a macro inside a for loop or a macro",
            ),
            ("{% break %}", "outside a for loop"),
            (
                "{% macro m() %}{% break %}{% endmacro %}",
                "outside a for loop",
            ),
        ] {
            let e = ChatTemplate::parse(src).err().map(|e| e.to_string());
            assert!(
                e.as_deref().is_some_and(|e| e.contains(want)),
                "{src}: {e:?}"
            );
        }
        for (src, want) in [
            (
                "{% macro m(a) %}{% endmacro %}{{ m(1, 2) }}",
                "at most 1 argument",
            ),
            (
                "{% macro m(a) %}{% endmacro %}{{ m(c=1) }}",
                "takes no argument c",
            ),
            (
                "{% macro m(a) %}{% endmacro %}{{ m(1, a=2) }}",
                "given twice",
            ),
            ("{% macro m() %}x{% endmacro %}{{ m }}", "macro m rendered"),
            (
                "{% macro m() %}x{% endmacro %}{{ [m] }}",
                "macro m used as a value",
            ),
            (
                "{% macro m() %}{{ varargs }}{% endmacro %}{{ m() }}",
                "naming varargs",
            ),
            (
                "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}",
                "nested deeper",
            ),
            (
                "{{ 'x' | capitalize(1) }}",
                "|capitalize takes no arguments",
            ),
            ("{{ 'x' | length(1) }}", "|length takes no arguments"),
            ("{{ 'x' | tojson(foo=2) }}", "tojson(foo=...)"),
            ("{{ 'ǆa' | capitalize }}", "U+01C6"),
        ] {
            let e = render_err(src, json!({}));
            assert!(e.contains(want), "{src}: {e}");
        }
    }

    /// Parses on a thread with a fixed 2 MiB stack, the least a spawned thread gets by default,
    /// so the result does not depend on the test harness's stack.
    fn parse_on_small_stack(src: String) -> Result<(), String> {
        std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || {
                ChatTemplate::parse(&src)
                    .map(drop)
                    .map_err(|e| e.to_string())
            })
            .expect("spawns")
            .join()
            .expect("the parse returns")
    }

    /// A template nested past `MAX_NESTING` is a named error with its byte offset, never a stack
    /// overflow. 2037 levels is where a release build overflowed an 8 MiB stack; each shape is
    /// one way the parser recurses.
    #[test]
    fn nesting_past_the_limit_is_a_named_error() {
        let n = 2037;
        for (name, src) in [
            (
                "parentheses",
                format!("{{{{ {}e{} }}}}", "(".repeat(n), ")".repeat(n)),
            ),
            (
                "brackets",
                format!("{{{{ {}e{} }}}}", "[".repeat(n), "]".repeat(n)),
            ),
            (
                "braces",
                format!("{{{{ {}e{} }}}}", "{0:".repeat(n), "}".repeat(n)),
            ),
            (
                "call arguments",
                format!("{{{{ {}e{} }}}}", "f(".repeat(n), ")".repeat(n)),
            ),
            (
                "subscripts",
                format!("{{{{ {}e{} }}}}", "a[".repeat(n), "]".repeat(n)),
            ),
            ("not", format!("{{{{ {}e }}}}", "not ".repeat(n))),
            ("minus", format!("{{{{ {}e }}}}", "-".repeat(n))),
            (
                "else branches",
                format!("{{{{ {}c }}}}", "a if b else ".repeat(n)),
            ),
            (
                "if blocks",
                format!("{}x{}", "{% if a %}".repeat(n), "{% endif %}".repeat(n)),
            ),
            (
                "for blocks",
                format!(
                    "{}x{}",
                    "{% for a in b %}".repeat(n),
                    "{% endfor %}".repeat(n)
                ),
            ),
        ] {
            let e = parse_on_small_stack(src).expect_err(name);
            assert!(
                e.starts_with("chat template: template nesting deeper than 64 at byte "),
                "{name}: {e}"
            );
        }
    }

    /// The limit is exact, counts bytes where a multibyte character comes first, and a template
    /// at the limit still parses: 64 levels of expression (the tag's own included) and 64 of
    /// blocks (the top level included).
    #[test]
    fn nesting_limit_is_64_levels_and_offsets_are_bytes() {
        let parens = |k: usize| format!("{{{{ {}e{} }}}}", "(".repeat(k), ")".repeat(k));
        parse_on_small_stack(parens(63)).expect("64 levels parse");
        assert_eq!(
            parse_on_small_stack(parens(64)).expect_err("65 levels"),
            "chat template: template nesting deeper than 64 at byte 64 of the expression"
        );
        let ifs = |k: usize| format!("{}x{}", "{% if a %}".repeat(k), "{% endif %}".repeat(k));
        parse_on_small_stack(ifs(63)).expect("64 blocks parse");
        assert_eq!(
            parse_on_small_stack(ifs(64)).expect_err("65 blocks"),
            "chat template: template nesting deeper than 64 at byte 630"
        );
        // `'é' ~ ` is 7 bytes and 6 characters: the 65th level opens at the `e`.
        let after_multibyte = format!("{{{{ 'é' ~ {}e{} }}}}", "(".repeat(64), ")".repeat(64));
        assert_eq!(
            parse_on_small_stack(after_multibyte).expect_err("65 levels"),
            "chat template: template nesting deeper than 64 at byte 71 of the expression"
        );
    }

    /// `capitalize`, `tojson(ensure_ascii=...)` and string subscripts as
    /// jinja2 renders them.
    #[test]
    fn capitalize_ascii_json_and_string_subscripts_follow_jinja2() {
        for (src, want) in [
            ("{{ 'hELLO wORLD' | capitalize }}", "Hello world"),
            ("{{ 'max' | capitalize }}", "Max"),
            ("{{ 'ΑΣ' | capitalize }}", "Ας"),
            ("{{ '' | capitalize }}", ""),
            ("{{ 3 | capitalize }}", "3"),
            ("{{ 'é' | tojson }}", "\"é\""),
            (
                "{{ 'é😀' | tojson(ensure_ascii=True) }}",
                "\"\\u00e9\\ud83d\\ude00\"",
            ),
            ("{{ 'é' | tojson(ensure_ascii=False) }}", "\"é\""),
            ("{{ 'é' | tojson(1) }}", "\"\\u00e9\""),
            (
                "{{ 'abc'[0] }}|{{ 'abc'[5] is defined }}|{{ 'abc'[-1] }}",
                "a|False|c",
            ),
        ] {
            assert_eq!(render(src, json!({})), want, "{src}");
        }
    }

    fn v(json: &str) -> Value {
        serde_json::from_str(json).expect("vars")
    }

    /// Every case that does not render as jinja2 does: `Ok` is jinja2's output,
    /// `Err` a text this engine's error must contain (where jinja2 fails too,
    /// or renders what this engine refuses by name, marked at the case).
    fn mismatches(cases: &[(&str, Value, Result<&str, &str>)]) -> Vec<String> {
        let mut bad = Vec::new();
        for (src, vars, want) in cases {
            let Value::Object(m) = vars else {
                panic!("vars")
            };
            let got = ChatTemplate::parse(src).and_then(|t| t.render(m));
            match (want, &got) {
                (Ok(w), Ok(g)) if w == g => {}
                (Err(part), Err(e)) if e.to_string().contains(part) => {}
                _ => bad.push(format!("{src}: want {want:?}, got {got:?}")),
            }
        }
        bad
    }

    /// A call's positional and keyword arguments as Python takes them: `split`'s
    /// `sep` and `maxsplit` by name, `range`'s step, `namespace`'s mapping, the
    /// `start`/`end` of `startswith`/`endswith`; an argument Python refuses is
    /// refused by name, never dropped.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn call_arguments_follow_python() {
        let bad = mismatches(&[
            (
                "{{ 'a,b,c'.split(',', maxsplit=1) | tojson }}",
                v(r#"{}"#),
                Ok("[\"a\", \"b,c\"]"),
            ),
            (
                "{{ 'a b c'.split(maxsplit=1) | tojson }}",
                v(r#"{}"#),
                Ok("[\"a\", \"b c\"]"),
            ),
            (
                "{{ 'a,b'.split(sep=',') | tojson }}",
                v(r#"{}"#),
                Ok("[\"a\", \"b\"]"),
            ),
            (
                "{{ 'a,b'.split(',', sep=',') }}",
                v(r#"{}"#),
                Err("split(): sep given twice"),
            ),
            (
                "{{ 'a'.split(foo=1) }}",
                v(r#"{}"#),
                Err("split() takes no argument foo"),
            ),
            (
                "{% for i in range(0, 10, 3) %}{{ i }}{% endfor %}",
                v(r#"{}"#),
                Ok("0369"),
            ),
            (
                "{% for i in range(5, 0, -2) %}{{ i }}{% endfor %}",
                v(r#"{}"#),
                Ok("531"),
            ),
            (
                "{{ range(1, 2, 0) }}",
                v(r#"{}"#),
                Err("range() step must not be zero"),
            ),
            (
                "{{ range(1, 2, 3, 4) }}",
                v(r#"{}"#),
                Err("range() takes 1 to 3 arguments"),
            ),
            (
                "{{ range(stop=3) }}",
                v(r#"{}"#),
                Err("range() takes no keyword arguments"),
            ),
            (
                "{% set ns = namespace({'a': 1}, b=2) %}{{ ns.a }}{{ ns.b }}",
                v(r#"{}"#),
                Ok("12"),
            ),
            (
                "{{ namespace(1) }}",
                v(r#"{}"#),
                Err("namespace() takes a mapping"),
            ),
            (
                "{{ 'x'.startswith(['x']) }}",
                v(r#"{}"#),
                Err("startswith() takes a string"),
            ),
            (
                "{{ 'xy'.startswith('y', 1) }}{{ 'xy'.endswith('x', 0, 1) }}{{ 'xy'.startswith('x', -1) }}{{ 'xy'.endswith('y', none, -1) }}",
                v(r#"{}"#),
                Ok("TrueTrueFalseFalse"),
            ),
            (
                "{{ d.get('a', 1, 2) }}",
                v(r#"{"d": {}}"#),
                Err("get() takes 1 or 2 arguments"),
            ),
            (
                "{{ d.get('a', default=1) }}",
                v(r#"{"d": {}}"#),
                Err("get() takes no keyword arguments"),
            ),
            (
                "{{ d.items(1) }}",
                v(r#"{"d": {}}"#),
                Err("items() takes no arguments"),
            ),
            (
                "{{ 'a'.strip('a', 'b') }}",
                v(r#"{}"#),
                Err("strip() takes at most 1 argument"),
            ),
            (
                "{{ 'a'.strip(chars='a') }}",
                v(r#"{}"#),
                Err("strip() takes no keyword arguments"),
            ),
            (
                "{{ raise_exception('a', 'b') }}",
                v(r#"{}"#),
                Err("raise_exception() takes 1 argument"),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// `str.format` as Python runs it: `{}` takes the next positional argument, `{N}` the Nth, `{name}`
    /// a keyword argument, `{{` and `}}` are braces, each value is its `str()` (or `repr()` under
    /// `!r`), and an argument no field names is ignored; the HF template of Tencent's Hy4-flash writes
    /// `'<｜hy_start{}｜>'.format(HYTK)` twenty-two times. What Python refuses is refused (a missing
    /// argument, `{}` with `{0}`, a single brace); what Python accepts and this engine does not (a format
    /// spec, `!a`, an attribute or an index in a field) is refused by name, never rendered another way.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn str_format_follows_python() {
        let bad = mismatches(&[
            (
                "{{ '<｜hy_start{}｜>'.format(':6124c78e') }}",
                v(r#"{}"#),
                Ok("<｜hy_start:6124c78e｜>"),
            ),
            ("{{ '{}{}'.format(1, 'a') }}", v(r#"{}"#), Ok("1a")),
            ("{{ '{1}{0}{1}'.format('a', 'b') }}", v(r#"{}"#), Ok("bab")),
            ("{{ '{a}-{b}'.format(b=2, a='x') }}", v(r#"{}"#), Ok("x-2")),
            ("{{ '{{}} {{{}}}'.format('x') }}", v(r#"{}"#), Ok("{} {x}")),
            (
                "{{ '{}|{}|{}|{}|{}'.format(true, none, 1.5, [1, 'a'], {'k': 'v'}) }}",
                v(r#"{}"#),
                Ok("True|None|1.5|[1, 'a']|{'k': 'v'}"),
            ),
            (
                "{{ '{!r}|{!r}|{!r}'.format(1, none, [\"b'c\"]) }}",
                v(r#"{}"#),
                Ok("1|None|[\"b'c\"]"),
            ),
            ("{{ '{0!s}{0!r}'.format('a') }}", v(r#"{}"#), Ok("a'a'")),
            ("{{ '[{}]'.format(u) }}", v(r#"{}"#), Ok("[]")),
            ("{{ '[{!r}]'.format(u) }}", v(r#"{}"#), Ok("[Undefined]")),
            (
                "{{ 'x'.format(1, 2) }}{{ 'y'.format(z=1) }}",
                v(r#"{}"#),
                Ok("xy"),
            ),
            (
                "{{ '한{}🙂{}'.format('é', '😀') }}",
                v(r#"{}"#),
                Ok("한é🙂😀"),
            ),
            (
                "{% set ns = namespace(a=1) %}{{ '{}'.format(ns) }}{{ '{}'.format(range(3)) }}",
                v(r#"{}"#),
                Ok("<Namespace {'a': 1}>range(0, 3)"),
            ),
            (
                "{% set HYTK = ':6124c78e' %}{% set t = '<think{}>'.format(HYTK) %}{{ t }}{{ t | length }}",
                v(r#"{}"#),
                Ok("<think:6124c78e>16"),
            ),
            (
                "{{ '{}'.format() }}",
                v(r#"{}"#),
                Err("replacement index 0 out of range for positional args tuple (0 given)"),
            ),
            (
                "{{ '{}{}'.format(1) }}",
                v(r#"{}"#),
                Err("replacement index 1 out of range for positional args tuple (1 given)"),
            ),
            (
                "{{ '{1}'.format('a') }}",
                v(r#"{}"#),
                Err("replacement index 1 out of range"),
            ),
            (
                "{{ '{a}'.format() }}",
                v(r#"{}"#),
                Err("no keyword argument a"),
            ),
            (
                "{{ '{}{0}'.format(1) }}",
                v(r#"{}"#),
                Err("cannot switch from automatic field numbering to manual field specification"),
            ),
            (
                "{{ '{0}{}'.format(1) }}",
                v(r#"{}"#),
                Err("cannot switch from manual field specification to automatic field numbering"),
            ),
            (
                "{{ 'a{'.format() }}",
                v(r#"{}"#),
                Err("single '{' encountered in format string"),
            ),
            (
                "{{ '{abc'.format() }}",
                v(r#"{}"#),
                Err("expected '}' before end of string"),
            ),
            (
                "{{ 'a}'.format() }}",
                v(r#"{}"#),
                Err("single '}' encountered in format string"),
            ),
            (
                "{{ '{:>3}'.format('a') }}",
                v(r#"{}"#),
                Err("the format spec \">3\" is not supported"),
            ),
            (
                "{{ '{!a}'.format('a') }}",
                v(r#"{}"#),
                Err("the conversion !a is not supported"),
            ),
            (
                "{{ '{0.x}'.format('a') }}",
                v(r#"{}"#),
                Err("the field \"0.x\" is not supported"),
            ),
            (
                "{{ '{0[k]}'.format({'k': 1}) }}",
                v(r#"{}"#),
                Err("the field \"0[k]\" is not supported"),
            ),
            (
                "{{ (1).format() }}",
                v(r#"{}"#),
                Err("no method format() on"),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// `{{ value }}` is Python's `str()`: lists and dicts as their `repr` (strings
    /// quoted and escaped as `repr` does, floats in `repr`'s shortest form), a
    /// namespace as `<Namespace {...}>`, a range as `range(start, stop)`, dict keys
    /// in insertion order; an undefined value a namespace keeps stays undefined.
    /// What `tojson` cannot serialize is refused as jinja2 refuses it, and an
    /// undefined value or a namespace inside a list or dict literal by name.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn values_render_as_python_str() {
        let bad = mismatches(&[
            (
                "{{ [1, 'a', \"b'c\", none, true, 1.5, {'k': [2]}] }}",
                v(r#"{}"#),
                Ok("[1, 'a', \"b'c\", None, True, 1.5, {'k': [2]}]"),
            ),
            (
                "{% set ns = namespace(a=1, b='x') %}{{ ns }}",
                v(r#"{}"#),
                Ok("<Namespace {'a': 1, 'b': 'x'}>"),
            ),
            (
                "{{ s }}",
                v(
                    r#"{"s": ["\u0301", "\u007f", "\u200b", "\u00a0", "\u00e9", "\ud55c", "\n\t\\", "'", "'\"", "\ufe0f", "\udb40\udc01", "\u0085", "\ud83d\ude00", "\u00ad"]}"#,
                ),
                Ok(
                    "['\u{301}', '\\x7f', '\\u200b', '\\xa0', 'é', '한', '\\n\\t\\\\', \"'\", '\\'\"', '\u{fe0f}', '\\U000e0001', '\\x85', '😀', '\\xad']",
                ),
            ),
            (
                "{{ f }}|{{ f[0] }}|{{ f[2] }}|{{ f[5] }}|{{ f | tojson }}",
                v(
                    r#"{"f": [1e+16, 0.1, 1e-05, 2.0, 123456789.123, -0.0, 1e+22, 5e-324, 1000000000000000.0, 0.0001]}"#,
                ),
                Ok(
                    "[1e+16, 0.1, 1e-05, 2.0, 123456789.123, -0.0, 1e+22, 5e-324, 1000000000000000.0, 0.0001]|1e+16|1e-05|-0.0|[1e+16, 0.1, 1e-05, 2.0, 123456789.123, -0.0, 1e+22, 5e-324, 1000000000000000.0, 0.0001]",
                ),
            ),
            (
                "{{ [x] }}",
                v(r#"{}"#),
                Err("an undefined value inside a list or dict"),
            ), // jinja2 renders '[Undefined]': refused by name
            (
                "{{ {'a': x} }}",
                v(r#"{}"#),
                Err("an undefined value inside a list or dict"),
            ), // jinja2 renders "{'a': Undefined}": refused by name
            (
                "{{ x | tojson }}",
                v(r#"{}"#),
                Err("tojson of an undefined value"),
            ),
            (
                "{% set ns = namespace(a=1) %}{{ ns | tojson }}",
                v(r#"{}"#),
                Err("tojson of a namespace"),
            ),
            (
                "{% set ns = namespace(a=1) %}{{ [ns] }}",
                v(r#"{}"#),
                Err("a namespace inside a list or dict"),
            ), // jinja2 renders "[<Namespace {'a': 1}>]": refused by name
            (
                "{% set ns = namespace(t=none) %}{% set ns.t = m.missing %}{{ ns.t is defined }}|{{ ns.t }}|",
                v(r#"{"m": {}}"#),
                Ok("False||"),
            ),
            (
                "{{ {'b': 1, 'a': 2} }}|{{ {'b': 1, 'a': 2} | tojson }}|{% for k, v in {'b': 1, 'a': 2}.items() %}{{ k }}{% endfor %}",
                v(r#"{}"#),
                Ok("{'b': 1, 'a': 2}|{\"b\": 1, \"a\": 2}|ba"),
            ),
            (
                "{{ range(3) }}|{{ range(1, 5, 2) }}|{{ range(3) | length }}|{{ range(0) }}|{{ range(-2) | length }}",
                v(r#"{}"#),
                Ok("range(0, 3)|range(1, 5, 2)|3|range(0, 0)|0"),
            ),
            (
                "{{ range(3) | tojson }}",
                v(r#"{}"#),
                Err("tojson of a range"),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// The filters and tests Inkling 2's templates use, as jinja2 3.1.2 renders them (the
    /// reference's own engine is the serve gate's): `int` and `float` with their defaults,
    /// `dictsort` and `sort` (stable, case-folded unless `case_sensitive`, by an item's index),
    /// `is integer` (not a boolean) and `is float`, and a tuple as `tojson`'s `separators`.
    /// FAIL-first: with the filters out, each of these is "unsupported filter".
    #[test]
    fn inkling_templates_filters_follow_jinja2() {
        let bad = mismatches(&[
            (
                "{{ '5'|int }}|{{ ' 7 '|int }}|{{ '+5'|int }}|{{ '-05'|int }}|{{ '1.9'|int }}|{{ 'x'|int }}|{{ 'x'|int(3) }}|{{ 2.7|int }}|{{ -2.7|int }}|{{ true|int }}|{{ none|int }}|{{ [1]|int(9) }}",
                v("{}"),
                Ok("5|7|5|-5|1|0|3|2|-2|1|0|9"),
            ),
            (
                "{{ '1.5'|float }}|{{ 'x'|float }}|{{ 'x'|float(-1.0) }}|{{ 3|float }}|{{ true|float }}|{{ ' 2e3 '|float }}|{{ none|float(7) }}",
                v("{}"),
                Ok("1.5|0.0|-1.0|3.0|1.0|2000.0|7"),
            ),
            (
                "{{ 1 is integer }}|{{ true is integer }}|{{ 1.0 is integer }}|{{ 1.0 is float }}|{{ 1 is float }}|{{ 'a' is integer }}|{{ true is float }}",
                v("{}"),
                Ok("True|False|False|True|False|False|False"),
            ),
            (
                "{% for k, v in d|dictsort %}{{ k }}={{ v }};{% endfor %}|{% for k, v in d|dictsort(case_sensitive=true) %}{{ k }}={{ v }};{% endfor %}|{% for k, v in d|dictsort(by='value', reverse=true) %}{{ k }}={{ v }};{% endfor %}",
                v(r#"{"d": {"b": 1, "B": 3, "a": 2, "é": 0}}"#),
                Ok("a=2;b=1;B=3;é=0;|B=3;a=2;b=1;é=0;|B=3;a=2;b=1;é=0;"),
            ),
            (
                "{{ l|sort|tojson }}|{{ l|sort(reverse=true)|tojson }}|{{ w|sort|tojson }}|{{ w|sort(case_sensitive=true)|tojson }}|{{ p|sort(attribute=0)|tojson }}|{{ p|sort(attribute=1)|tojson }}|{{ m|sort|tojson }}",
                v(
                    r#"{"l": [3, 1, 2, 1.5], "w": ["b", "A", "a", "B"], "p": [[2, "x"], [1, "y"]], "m": {"b": 1, "a": 2}}"#,
                ),
                Ok(
                    "[1, 1.5, 2, 3]|[3, 2, 1.5, 1]|[\"A\", \"a\", \"b\", \"B\"]|[\"A\", \"B\", \"a\", \"b\"]|[[1, \"y\"], [2, \"x\"]]|[[2, \"x\"], [1, \"y\"]]|[\"a\", \"b\"]",
                ),
            ),
            (
                "{{ d | tojson(sort_keys=true, separators=(',', ':')) }}",
                v(r#"{"d": {"b": [1, 2], "a": {"z": 1, "y": "é"}}}"#),
                Ok("{\"a\":{\"y\":\"é\",\"z\":1},\"b\":[1,2]}"),
            ),
            ("{{ ('a', 'b') }}", v("{}"), Err("tuple literal")),
            (
                "{{ d | tojson(indent=(1, 2)) }}",
                v(r#"{"d": 1}"#),
                Err("tuple literal"),
            ),
            ("{{ [1, 'a'] | sort }}", v("{}"), Err("|sort cannot order")),
            (
                "{{ d | dictsort(by='size') }}",
                v(r#"{"d": {"a": 1}}"#),
                Err("not \"key\" or \"value\""),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// `tojson` is the HF environment's `json.dumps` filter: `ensure_ascii`,
    /// `indent` (a count or a string), `separators` and `sort_keys`, by name or
    /// in that order.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn tojson_takes_hf_options() {
        let bad = mismatches(&[
            (
                "{{ d | tojson(indent=2) }}",
                v(r#"{"d": {"b": [1, {"c": []}], "a": {}}}"#),
                Ok("{\n  \"b\": [\n    1,\n    {\n      \"c\": []\n    }\n  ],\n  \"a\": {}\n}"),
            ),
            (
                "{{ d | tojson(indent='\\t', sort_keys=true) }}",
                v(r#"{"d": {"b": [1, 2], "a": 1}}"#),
                Ok("{\n\t\"a\": 1,\n\t\"b\": [\n\t\t1,\n\t\t2\n\t]\n}"),
            ),
            (
                "{{ d | tojson(separators=[',', ':']) }}",
                v(r#"{"d": {"b": [1, 2], "a": 1}}"#),
                Ok("{\"b\":[1,2],\"a\":1}"),
            ),
            (
                "{{ d | tojson(False, 0) }}",
                v(r#"{"d": {"b": [1, 2], "a": 1}}"#),
                Ok("{\n\"b\": [\n1,\n2\n],\n\"a\": 1\n}"),
            ),
            (
                "{{ e | tojson(ensure_ascii=true, indent='é') }}",
                v(r#"{"e": {"\u00e9": ["\u00fc"]}}"#),
                Ok("{\né\"\\u00e9\": [\néé\"\\u00fc\"\né]\n}"),
            ),
            (
                "{{ d | tojson(indent=none) }}|{{ d | tojson(indent=-1) }}",
                v(r#"{"d": {"b": [1, 2], "a": 1}}"#),
                Ok("{\"b\": [1, 2], \"a\": 1}|{\n\"b\": [\n1,\n2\n],\n\"a\": 1\n}"),
            ),
            (
                "{{ d | tojson(foo=1) }}",
                v(r#"{"d": {"b": [1, 2], "a": 1}}"#),
                Err("tojson(foo=...) is not supported"),
            ),
            (
                "{{ d | tojson(1, 2, 3, 4, 5) }}",
                v(r#"{"d": {"b": [1, 2], "a": 1}}"#),
                Err("tojson takes at most 4 positional arguments"),
            ),
            (
                "{{ d | tojson(separators=[',']) }}",
                v(r#"{"d": {"b": [1, 2], "a": 1}}"#),
                Err("tojson separators must be a pair of strings"),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// Whitespace is Python's `str.isspace`, U+001C–U+001F included: for `strip`,
    /// `split`, `| trim` and `-` whitespace control.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn whitespace_is_python_isspace() {
        let bad = mismatches(&[
            (
                "[{{ w.strip() }}]{{ w2.split() | tojson }}[{{ w3 | trim }}]",
                v(r#"{"w": "\u001c a \u001f", "w2": "a\u001db", "w3": "\u001e x"}"#),
                Ok("[a][\"a\", \"b\"][x]"),
            ),
            (
                "a\u{1c}{{- 'b' }}|{{ 'c' -}}\u{1f}d",
                v(r#"{}"#),
                Ok("ab|cd"),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// `| length` of a value with no length is an error (of an undefined one, 0),
    /// and a string literal's escapes are Python's `unicode-escape` (`\N{...}`
    /// refused by name).
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn length_and_string_escapes_follow_jinja2() {
        let bad = mismatches(&[
            ("{{ 3 | length }}", v(r#"{}"#), Err("int has no length")),
            ("{{ x | length }}", v(r#"{}"#), Ok("0")),
            ("{{ none | length }}", v(r#"{}"#), Err("none has no length")),
            ("{{ true | length }}", v(r#"{}"#), Err("bool has no length")),
            (
                "{% set ns = namespace() %}{{ ns | length }}",
                v(r#"{}"#),
                Err("namespace has no length"),
            ),
            (
                "{{ '\\u00e9\\x41\\q\\a\\101\\b\\f\\v\\0' | tojson }}",
                v(r#"{}"#),
                Ok("\"éA\\\\q\\u0007A\\b\\f\\u000b\\u0000\""),
            ),
            ("{{ '\\U0001F600' }}", v(r#"{}"#), Ok("😀")),
            (
                "{{ '\\N{BULLET}' }}",
                v(r#"{}"#),
                Err("\\N{...} escapes are not supported"),
            ), // jinja2 renders '•': refused by name
            ("{{ 'a\\\nb' }}", v(r#"{}"#), Ok("ab")),
            ("{{ '\\x4' }}", v(r#"{}"#), Err("truncated \\x escape")),
            ("{{ '\\ud800' | tojson }}", v(r#"{}"#), Err("surrogate")),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// `for … in … if cond` filters the items before the loop counts them;
    /// `loop.previtem`/`nextitem`/`depth`/`depth0`; `//` and `%` round toward
    /// negative infinity; division by zero and a non-finite result are errors;
    /// `==` and `in` compare booleans with numbers as Python does.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn loop_filters_and_arithmetic_follow_python() {
        let bad = mismatches(&[
            (
                "{% for x in [1, 0, 2] if x %}{{ x }}{{ loop.length }}{{ loop.index }}{% endfor %}",
                v(r#"{}"#),
                Ok("121222"),
            ),
            (
                "{% for k, v in d.items() if v %}{{ k }}{% endfor %}",
                v(r#"{"d": {"b": 1, "a": 0, "c": 2}}"#),
                Ok("bc"),
            ),
            (
                "{% for x in [1, 2, 3] %}{{ loop.previtem }}/{{ loop.nextitem }}/{{ loop.depth }}{{ loop.depth0 }};{% endfor %}",
                v(r#"{}"#),
                Ok("/2/10;1/3/10;2//10;"),
            ),
            (
                "{% for x in [1, 2] %}{{ loop.previtem is defined }}{{ loop.nextitem is defined }}{% endfor %}",
                v(r#"{}"#),
                Ok("FalseTrueTrueFalse"),
            ),
            (
                "{{ 7 // -3 }} {{ 7 % -3 }} {{ -7 // 2 }} {{ -1.5 % 1 }} {{ 1.5 % -1 }} {{ 7.5 // -2 }} {{ -7 % 3 }} {{ 7 % 3 }} {{ -7.5 // 2 }} {{ 2.5 % 1 }}",
                v(r#"{}"#),
                Ok("-3 -2 -4 0.5 -0.5 -4.0 2 1 -4.0 0.5"),
            ),
            ("{{ 1 / 0 }}", v(r#"{}"#), Err("division by zero")),
            ("{{ 1 // 0 }}", v(r#"{}"#), Err("division by zero")),
            ("{{ 1.5 % 0 }}", v(r#"{}"#), Err("division by zero")),
            (
                "{{ f * 10 }}",
                v(r#"{"f": 1e+308}"#),
                Err("not a finite number"),
            ), // jinja2 renders 'inf': refused by name
            (
                "{{ 1 == true }}{{ [1] == [true] }}{{ 1 in [true] }}{{ 0 == false }}{{ 1.0 == true }}{{ {'a': 1} == {'a': true} }}{{ 'a' == 'a' }}{{ none == false }}{{ 2 == true }}",
                v(r#"{}"#),
                Ok("TrueTrueTrueTrueTrueTrueTrueFalseFalse"),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// jinja2's lexer newlines (`\r\n` and `\r` as `\n`, one trailing
    /// newline dropped) and its escape of a non-ASCII character after a
    /// backslash; the tests on a namespace, an undefined value and a range;
    /// a range's items, attributes, truth, membership and equality; booleans
    /// as integers in arithmetic; `in` a string with a non-string refused.
    /// Each `Ok` is jinja2 3.1.6's render (Python 3.14) in the HF environment.
    #[test]
    fn newlines_tests_ranges_and_bools_follow_jinja2() {
        let bad = mismatches(&[
            ("a\n", v(r#"{}"#), Ok("a")),
            ("a\u{d}\nb\u{d}c\n\n", v(r#"{}"#), Ok("a\nb\nc\n")),
            ("{{ 'x\u{d}\ny' | tojson }}", v(r#"{}"#), Ok("\"x\\ny\"")),
            (
                "{{ '\\é' }}|{{ '\\😀' }}",
                v(r#"{}"#),
                Ok("\\xe9|\\U0001f600"),
            ),
            (
                "{% set ns = namespace() %}{{ ns is mapping }}{{ ns is iterable }}{{ ns is sequence }}",
                v(r#"{}"#),
                Ok("FalseFalseFalse"),
            ),
            (
                "{{ x is iterable }}{{ x is sequence }}{{ x is mapping }}{{ x is string }}",
                v(r#"{}"#),
                Ok("TrueTrueFalseFalse"),
            ),
            (
                "{{ range(3) is iterable }}{{ range(3) is sequence }}{{ range(3) is mapping }}{{ true is number }}{{ 1.5 is number }}",
                v(r#"{}"#),
                Ok("TrueTrueFalseTrueTrue"),
            ),
            (
                "{{ range(5)[1] }}{{ range(5)[-1] }}{{ range(1, 9, 3)[2] }}|{{ range(5)[7] }}|{{ range(1, 9, 3).step }}",
                v(r#"{}"#),
                Ok("147||3"),
            ),
            (
                "{% if range(0) %}a{% else %}b{% endif %}{% if range(1) %}c{% endif %}",
                v(r#"{}"#),
                Ok("bc"),
            ),
            (
                "{{ 2 in range(3) }}{{ 5 in range(3) }}{{ 4 in range(0, 9, 2) }}{{ 3 in range(0, 9, 2) }}{{ 2.0 in range(3) }}{{ -1 in range(5, -3, -3) }}",
                v(r#"{}"#),
                Ok("TrueFalseTrueFalseTrueTrue"),
            ),
            (
                "{{ range(3) == range(3) }}{{ range(3) == [0, 1, 2] }}{{ range(0) == range(2, 1) }}",
                v(r#"{}"#),
                Ok("TrueFalseTrue"),
            ),
            ("{{ range(3)[0:2] }}", v(r#"{}"#), Err("cannot slice")), // jinja2 renders 'range(0, 2)': refused by name
            ("{{ 'a' ~ range(2) }}", v(r#"{}"#), Ok("arange(0, 2)")),
            (
                "{% set ns = namespace(a=1) %}{% set ns.b = ns %}{{ ns.b.a }}|{{ ns }}",
                v(r#"{}"#),
                Ok("1|<Namespace {'a': 1, 'b': <Namespace {...}>}>"),
            ),
            (
                "{% set ns = namespace(a=1) %}{% set m = namespace(n=ns) %}{% set ns.m = m %}{{ ns }}",
                v(r#"{}"#),
                Ok("<Namespace {'a': 1, 'm': <Namespace {'n': <Namespace {...}>}>}>"),
            ),
            (
                "{{ true + 1 }}|{{ true * 2.5 }}|{{ 7 / 2 }}|{{ -(3) }}",
                v(r#"{}"#),
                Ok("2|2.5|3.5|-3"),
            ),
            (
                "{{ 1 in 'abc' }}",
                v(r#"{}"#),
                Err("`in` a string needs a string"),
            ),
        ]);
        assert!(
            bad.is_empty(),
            "{} of the cases:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// `tojson` writes a float as Python does by default and as llama.cpp's jinja runtime does
    /// under [`Floats::Cpp`] (a C++ `ostream`'s double: C's `printf("%g")`); an integer, a string
    /// and the layout around the float are the same in both. Each Cpp text is `'%g' % x` in
    /// CPython, each Python text its `repr(x)`.
    #[test]
    fn tojson_writes_a_float_as_either_runtime_does() {
        let t = ChatTemplate::parse("{{ x | tojson }}").expect("parses");
        let one = |x: Value, floats: Floats| {
            let Value::Object(m) = json!({ "x": x }) else {
                unreachable!()
            };
            t.render_with(&m, floats).expect("renders")
        };
        for (f, cpp, py) in [
            (1250.0, "1250", "1250.0"),
            (0.1, "0.1", "0.1"),
            (1_234_567.0, "1.23457e+06", "1234567.0"),
            (100_000.0, "100000", "100000.0"),
            (999_999.5, "1e+06", "999999.5"),
            (1e-5, "1e-05", "1e-05"),
            (0.0001, "0.0001", "0.0001"),
            (1.234_567_89, "1.23457", "1.23456789"),
            (-2.5, "-2.5", "-2.5"),
            (1e16, "1e+16", "1e+16"),
            (123_456.7, "123457", "123456.7"),
            (0.0, "0", "0.0"),
            (-0.0, "-0", "-0.0"),
            (2.5e-7, "2.5e-07", "2.5e-07"),
            (99_999.95, "99999.9", "99999.95"),
        ] {
            assert_eq!(one(json!(f), Floats::Cpp), cpp, "{f:e} as C++");
            assert_eq!(one(json!(f), Floats::Python), py, "{f:e} as Python");
        }
        let mixed = json!({"total": 1250.0, "n": 3, "s": "1250.0", "l": [0.5, 2]});
        assert_eq!(
            one(mixed.clone(), Floats::Cpp),
            r#"{"total": 1250, "n": 3, "s": "1250.0", "l": [0.5, 2]}"#
        );
        assert_eq!(
            one(mixed, Floats::Python),
            r#"{"total": 1250.0, "n": 3, "s": "1250.0", "l": [0.5, 2]}"#
        );
        // `render` is Python's.
        let Value::Object(m) = json!({ "x": 1250.0 }) else {
            unreachable!()
        };
        assert_eq!(t.render(&m).expect("renders"), "1250.0");
    }
    /// `{% generation %}` renders its body, in a scope of its own: a `set` inside does not leak,
    /// the enclosing loop's names are seen, and a `break` inside is not the loop's.
    #[test]
    fn generation_block_renders_its_body() {
        let out = render(
            "{% set x = 1 %}{% for i in [1, 2] %}{% generation %}{% set x = 9 %}{{ i }}{{ x }};{% endgeneration %}{% endfor %}{{ x }}",
            json!({}),
        );
        assert_eq!(out, "19;29;1");
        for src in [
            "{% for i in [1] %}{% generation %}{% break %}{% endgeneration %}{% endfor %}",
            "{% generation %}x",
            "{% generation 1 %}x{% endgeneration %}",
        ] {
            assert!(ChatTemplate::parse(src).is_err(), "{src}");
        }
    }

    const RAON: &str = include_str!("../tests/fixtures/raon-chat-template.jinja");
    const RAON_RENDERS: &str = include_str!("../tests/fixtures/raon-renders.json");
    const LFM3: &str = include_str!("../tests/fixtures/lfm3-chat-template.jinja");
    const LFM3_RENDERS: &str = include_str!("../tests/fixtures/lfm3-renders.json");

    /// `template` renders as Python's jinja2 renders it in the Hugging Face environment, byte for
    /// byte, on each of the `count` cases of `renders` (a fixture's JSON): the prompt of a case
    /// that renders, and the template's own refusals by their texts.
    fn renders_as_jinja2(template: &str, renders: &str, count: usize) {
        let fixture: Value = serde_json::from_str(renders).expect("fixture JSON");
        let cases = fixture["cases"].as_array().expect("cases");
        assert_eq!(cases.len(), count);
        let t = ChatTemplate::parse(template).expect("the template parses");
        for case in cases {
            let name = case["name"].as_str().expect("name");
            let Value::Object(vars) = case["vars"].clone() else {
                panic!("{name}: vars");
            };
            match (case["prompt"].as_str(), case["error"].as_str()) {
                (Some(want), None) => {
                    assert_eq!(t.render(&vars).expect(name), want, "{name}");
                }
                (None, Some(want)) => {
                    let want = want.strip_prefix("TemplateError: ").expect(name);
                    let got = t.render(&vars).expect_err(name);
                    assert!(got.0.contains(want), "{name}: {got:?}");
                }
                other => panic!("{name}: {other:?}"),
            }
        }
    }

    /// Raon-1-mini's chat template renders as Python's jinja2 renders it in the Hugging Face
    /// environment, on every case of `raon-renders.json`: the thinking spans (kept, truncated from
    /// history, `enable_thinking` off), the content parts, the tool schemas and the calls and
    /// their answers, and the template's own refusals by their texts.
    #[test]
    fn raon_template_renders_as_jinja2() {
        renders_as_jinja2(RAON, RAON_RENDERS, 18);
    }

    /// LFM3-1.7B's chat template (the GGUF's own, which teaches the `<tool_call>` markup of
    /// `ToolFormat::QwenXml` and the `<think>` span) renders as Python's jinja2 renders it in the
    /// Hugging Face environment, on every case of `lfm3-renders.json`: the thinking spans (kept
    /// after the last user turn, kept in every turn, off), the content parts, the tool schemas, one
    /// call, two calls, a string argument value, the continued final message, and the refusal of
    /// JSON-encoded arguments by its text.
    #[test]
    fn lfm3_template_renders_as_jinja2() {
        renders_as_jinja2(LFM3, LFM3_RENDERS, 13);
    }

    const GLIMMER: &str = include_str!("../tests/fixtures/glimmer-chat-template.jinja");
    const GLIMMER_RENDERS: &str = include_str!("../tests/fixtures/glimmer-renders.json");

    /// Muse Glimmer 1.5's chat template (the folder's `chat_template.jinja`, which is the GGUF's own
    /// `tokenizer.chat_template` byte for byte) renders as Python's jinja2 renders it in the Hugging
    /// Face environment, on every case of `glimmer-renders.json`: the effort knob at its default
    /// (`xhigh`) and at low, medium and high, a system and a developer turn, one tool, two, and the
    /// namespaces whose names repeat or differ by case only (the valid-recipients line reads
    /// `rt.names | unique(case_sensitive=true) | sort(case_sensitive=true)`), a call and its answer
    /// by id, a `json_schema` response format, the media parts, and the template's own refusals by
    /// their texts. FAIL-first (2026-12-19): on the engine that refused every `unique` argument
    /// (`|unique takes no arguments`) each case that carries a tool is red, the one-tool case the
    /// first; a `unique` that ignored case or kept every item fails the namespace cases.
    #[test]
    fn glimmer_template_renders_as_jinja2() {
        renders_as_jinja2(GLIMMER, GLIMMER_RENDERS, 16);
    }

    const GLM54: &str = include_str!("../tests/fixtures/glm54-chat-template.jinja");
    const GLM54_RENDERS: &str = include_str!("../tests/fixtures/glm54-renders.json");

    /// GLM-5.4's chat template renders as Python's jinja2 renders it in the Hugging Face
    /// environment, on every case of `glm54-renders.json`: the effort line, the thinking spans of
    /// earlier turns kept and cleared, the content parts, the tool schemas with a deferred tool left
    /// out, tool answers put back in their calls' order by id, the same answers left as they are
    /// where an id repeats, a list of outputs in one tool turn, and a deferred tool's schema given
    /// by reference (`m.content.0.type`, a subscript written after a dot).
    #[test]
    fn glm54_template_renders_as_jinja2() {
        renders_as_jinja2(GLM54, GLM54_RENDERS, 17);
    }

    const LING33: &str = include_str!("../tests/fixtures/ling33-chat-template.jinja");
    const LING33_RENDERS: &str = include_str!("../tests/fixtures/ling33-renders.json");

    /// Ling 3.3's chat template renders as Python's jinja2 renders it in the Hugging Face
    /// environment, on every case of `ling33-renders.json`: the thinking switch and the instruction
    /// a system turn already holds, the tool schemas, the thinking of earlier turns kept and dropped
    /// (`preserve_thinking`) and split out of the content, the calls with argument values of every
    /// kind, results put back in their calls' order by id where the match is one to one and left as
    /// they came where it is not, media parts, and the template's own refusals by their texts.
    #[test]
    fn ling33_template_renders_as_jinja2() {
        renders_as_jinja2(LING33, LING33_RENDERS, 56);
    }

    /// The prompts of `ling33-renders.json` are the texts whose ids the tokenizer's gate holds to the
    /// publisher's (`crates/tokenizer/tests/ling33-chat-ids.tsv`), each one and in order: with the
    /// test above, a conversation's ids here are the publisher's, id for id.
    #[test]
    fn ling33_prompts_are_the_ones_whose_ids_are_pinned() {
        let fixture: Value = serde_json::from_str(LING33_RENDERS).expect("fixture JSON");
        let cases = fixture["cases"].as_array().expect("cases");
        let prompts = cases.iter().filter_map(|c| c["prompt"].as_str());
        let hex = |s: &str| s.bytes().map(|b| format!("{b:02x}")).collect::<String>();
        let pinned: Vec<&str> = include_str!("../../tokenizer/tests/ling33-chat-ids.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.split('\t').next().expect("a column"))
            .collect();
        assert_eq!(prompts.map(hex).collect::<Vec<_>>(), pinned);
        assert_eq!(pinned.len(), 53);
    }

    /// An integer after a dot is a subscript, as jinja2's parser reads it: of a list and of a
    /// string, one after another with no float between them, undefined past the end; a float
    /// elsewhere is a float, and any other token after a dot is refused.
    #[test]
    fn an_integer_after_a_dot_is_a_subscript() {
        let Value::Object(vars) = serde_json::json!({
            "x": [["a", "b"], {"k": ["c"]}], "s": "de", "y": [1.5]
        }) else {
            unreachable!()
        };
        for (src, want) in [
            ("{{ x.0.1 }}", "b"),
            ("{{ x.1.k.0 }}", "c"),
            ("{{ s.1 }}", "e"),
            ("{{ x.7 is defined }}", "False"),
            ("{{ x.0.7 is defined }}", "False"),
            ("{{ y.0 + 0.5 }}", "2.0"),
        ] {
            let t = ChatTemplate::parse(src).expect(src);
            assert_eq!(t.render(&vars).expect(src), want, "{src}");
        }
        for src in ["{{ x.'k' }}", "{{ x. }}", "{{ x.[0] }}"] {
            let e = ChatTemplate::parse(src).err().expect(src);
            assert!(e.0.contains("expected a name"), "{src}: {e:?}");
        }
    }

    /// `unique(case_sensitive=False, attribute=None)` as jinja2's `do_unique`: strings compare in
    /// their lower case unless `case_sensitive`, the first of equals is kept in its own spelling,
    /// `attribute` reads each item's key or index (a dotted path), and a number is no string, so it
    /// never case-folds.
    #[test]
    fn unique_takes_case_sensitive_and_attribute_as_jinja2_does() {
        let vars = json!({"rows": [
            {"n": "B", "k": 1}, {"n": "b", "k": 1}, {"n": "a", "k": 2}, {"n": "A", "k": 2}, {"n": "B", "k": 3}
        ], "pairs": [["x", 1], ["y", 2], ["X", 3]]});
        for (src, want) in [
            // The default is jinja2's: case-insensitive, the first spelling kept.
            (
                "{{ ['B', 'b', 'a', 'A', 'B'] | unique | join(',') }}",
                "B,a",
            ),
            (
                "{{ ['B', 'b', 'a', 'A', 'B'] | unique(case_sensitive=false) | join(',') }}",
                "B,a",
            ),
            (
                "{{ ['B', 'b', 'a', 'A', 'B'] | unique(case_sensitive=true) | join(',') }}",
                "B,b,a,A",
            ),
            ("{{ ['B', 'b', 'a'] | unique(true) | join(',') }}", "B,b,a"),
            (
                "{{ ['b', 'B', 'a'] | unique(case_sensitive=true) | sort(case_sensitive=true) \
                 | join(',') }}",
                "B,a,b",
            ),
            ("{{ 'aAbB' | unique | join }}", "ab"),
            ("{{ 'aAbB' | unique(case_sensitive=true) | join }}", "aAbB"),
            (
                "{{ [1, 1.0, 2, true] | unique(case_sensitive=true) | list | tojson }}",
                "[1, 2]",
            ),
            // `attribute` picks the key each item is compared by; the item itself is kept.
            (
                "{{ rows | unique(attribute='k') | map(attribute='n') | join(',') }}",
                "B,a,B",
            ),
            (
                "{{ rows | unique(attribute='n') | map(attribute='k') | join(',') }}",
                "1,2",
            ),
            (
                "{{ rows | unique(case_sensitive=true, attribute='n') | map(attribute='k') \
                 | join(',') }}",
                "1,1,2,2",
            ),
            (
                "{{ pairs | unique(attribute=0) | list | tojson }}",
                r#"[["x", 1], ["y", 2]]"#,
            ),
            (
                "{{ pairs | unique(case_sensitive=true, attribute=0) | list | tojson }}",
                r#"[["x", 1], ["y", 2], ["X", 3]]"#,
            ),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        for (src, want) in [
            (
                "{{ [1] | unique(attribute='x') }}",
                "|unique: attribute `x` of an item is undefined",
            ),
            (
                "{{ [{'a': 1}] | unique(attribute='b') }}",
                "|unique: attribute `b` of an item is undefined",
            ),
            (
                "{{ [1] | unique(1, 2, 3) }}",
                "|unique takes at most 2 arguments",
            ),
            (
                "{{ [1] | unique(nope=1) }}",
                "|unique takes no argument nope",
            ),
            (
                "{{ [1] | unique(attribute={}) }}",
                "|unique: the attribute must be a string or an integer",
            ),
            (
                "{{ [{'a': [1]}] | unique(attribute='a') }}",
                "|unique: [1] is not a value Python can hash",
            ),
        ] {
            let e = render_err(src, vars.clone());
            assert!(e.contains(want), "{src}: {e}");
        }
    }

    const ERGO: &str = include_str!("../../serve/tests/fixtures/ergo-chat-template.jinja");
    const ERGO_RENDERS: &str = include_str!("../../serve/tests/fixtures/ergo-renders.json");

    /// Amazon Ergo's chat template (the GGUF's own `tokenizer.chat_template`, byte for byte the
    /// fixture cut's and the mixed file's first shard) renders as Python's jinja2 renders it in the
    /// Hugging Face environment, on every case of `ergo-renders.json`: the default system prompt, a
    /// system turn, a developer turn, a Korean turn, no generation prompt, thinking off, the
    /// reasoning span of every assistant turn, the content parts, a null content, a tool-role turn
    /// before any call, the tool definitions after the system turn (the schemas built with
    /// `dict(…, **…)`), a call and its answer, two calls' answers in the order of their ids, an
    /// answer matching no call, a call with no id, two calls of one id (the ids read with `map`
    /// and `unique`), a string argument value, a call with no arguments key, a tool with no
    /// parameters, and the template's own refusals by their texts. Mutants: `**` arguments ignored
    /// at the call, and `unique` keeping every item: the schema and the one-id cases go red.
    #[test]
    fn ergo_template_renders_as_jinja2() {
        renders_as_jinja2(ERGO, ERGO_RENDERS, 26);
    }

    /// `| list` is jinja2's `do_list` (`list(value)`): a sequence's copy, a string's characters,
    /// a mapping's keys, a range's items; anything else is a named error, as `list()` raising is.
    #[test]
    fn list_filter_follows_jinja2() {
        let vars = json!({"a": [1, 2], "s": "héy", "m": {"b": 1, "a": 2}, "n": null, "x": 5});
        for (src, want) in [
            ("{{ a | list | tojson }}", "[1, 2]"),
            ("{{ s | list | tojson }}", r#"["h", "é", "y"]"#),
            ("{{ m | list | tojson }}", r#"["b", "a"]"#),
            ("{{ range(3) | list | tojson }}", "[0, 1, 2]"),
            ("{{ range(1, 7, 2) | list | tojson }}", "[1, 3, 5]"),
            // A copy, not the source itself: it concatenates, the source stays whole.
            ("{{ ([0] + (a | list)) | tojson }}", "[0, 1, 2]"),
            ("{{ ([] + (a | list)) | length }}", "2"),
            ("{{ a | length }}", "2"),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        for (src, want) in [
            (
                "{{ x | list }}",
                "|list needs a list, a mapping, a string or a range",
            ),
            (
                "{{ n | list }}",
                "|list needs a list, a mapping, a string or a range",
            ),
            ("{{ u | list }}", "|list of an undefined value"),
        ] {
            let e = render_err(src, vars.clone());
            assert!(e.contains(want), "{src}: {e}");
        }
    }

    /// A call's `**mapping` argument is Python's: its items are keyword arguments after the
    /// written ones, for a macro (each binds its parameter), a filter call, `namespace` and the
    /// `dict` global (a mapping's items, then each keyword argument's: a key repeated keeps its
    /// place and takes the later value). Each expected string is Python 3.12's own in the HF
    /// environment. Refused by name, as Python refuses them: a `**` of a non-mapping, a key two
    /// sources name, a positional argument after a keyword one, `dict` of two positional arguments
    /// or of a non-mapping. Amazon Ergo's chat template builds a tool's schema with
    /// `dict(schema.value, **{key: value})` (`ergo_template_renders_as_jinja2`).
    #[test]
    fn call_kwargs_unpack_follows_python() {
        let vars = json!({});
        for (src, want) in [
            (
                "{{ dict({'a': 1, 'b': 2}, **{'b': 3, 'c': 4}) | tojson(separators=(',', ':')) }}",
                r#"{"a":1,"b":3,"c":4}"#,
            ),
            ("{{ dict() | tojson }}", "{}"),
            ("{{ dict(a=1) | tojson }}", r#"{"a": 1}"#),
            (
                "{{ dict({'a': 1}, a=2) | tojson(separators=(',', ':')) }}",
                r#"{"a":2}"#,
            ),
            (
                "{% macro f(a, b=10) %}{{ a }}-{{ b }}{% endmacro %}\
                 {{ f(**{'a': 1, 'b': 2}) }}|{{ f(1, **{'b': 3}) }}|{{ f(**{'b': 4}, a=5) }}",
                "1-2|1-3|5-4",
            ),
            (
                "{{ [3, 1, 2] | sort(**{'reverse': true}) | tojson }}",
                "[3, 2, 1]",
            ),
            ("{{ namespace(**{'a': 1}).a }}", "1"),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        for (src, want) in [
            ("{{ dict(**[1]) }}", "** argument must be a mapping"),
            ("{{ dict(**{'a': 1}, a=2) }}", "given twice"),
            (
                "{% macro f(a) %}{{ a }}{% endmacro %}{{ f(1, **{'a': 2}) }}",
                "given twice",
            ),
            ("{{ dict(1) }}", "dict() argument must be a mapping"),
            (
                "{{ dict({'a': 1}, {'b': 2}) }}",
                "dict() takes at most 1 positional argument",
            ),
            (
                "{{ dict(none, **{'a': 1}) }}",
                "dict() argument must be a mapping",
            ),
        ] {
            let e = render_err(src, vars.clone());
            assert!(e.contains(want), "{src}: {e}");
        }
        // A positional argument after a `**` one is a syntax error in Python: refused at the parse.
        let e = ChatTemplate::parse("{{ dict(**{'a': 1}, 2) }}")
            .err()
            .expect("a positional argument after a ** argument");
        assert!(
            e.0.contains("positional argument after keyword argument"),
            "{e}"
        );
    }

    /// `| map(attribute='a.b', default=x)` is jinja2's `make_attrgetter` over each item (`x` stands in at
    /// every step of the path; where jinja2 gives an undefined value for an item without the attribute
    /// and no default, this refuses it by name: no list here holds one), and `| unique` keeps each item once at its first place, as Python's set holds
    /// it (`1` and `1.0` one item; a list or an object, which Python cannot hash, refused by name;
    /// strings by their lower case, which `unique_takes_case_sensitive_and_attribute_as_jinja2_does`
    /// pins with its arguments). The other form of `map` (`map('filter')`) is refused by name. Amazon Ergo's chat template reads the ids of a history's calls with
    /// `selectattr('id', 'defined') | map(attribute='id') | unique | list`.
    #[test]
    fn map_and_unique_follow_jinja2() {
        let vars = json!({"calls": [{"id": "a"}, {"id": "b"}, {"id": "a"}, {}]});
        for (src, want) in [
            (
                "{{ calls | selectattr('id', 'defined') | map(attribute='id') | unique | list \
                 | tojson(separators=(',', ':')) }}",
                r#"["a","b"]"#,
            ),
            (
                "{{ [{'n': 1}, {'n': 2}, {'n': 1}] | map(attribute='n') | tojson }}",
                "[1, 2, 1]",
            ),
            (
                "{{ calls | map(attribute='id', default='') | list | tojson }}",
                r#"["a", "b", "a", ""]"#,
            ),
            (
                "{{ [{'f': {'n': 1} }, {'f': {} }, {}] | map(attribute='f.n', default={'n': 0}) \
                 | tojson }}",
                r#"[1, {"n": 0}, 0]"#,
            ),
            ("{{ [3, 1, 3, 2, 1] | unique | tojson }}", "[3, 1, 2]"),
            ("{{ ['b', 'a', 'b'] | unique | join(',') }}", "b,a"),
            ("{{ 'abca' | unique | join }}", "abc"),
            ("{{ [1, 1.0, 2] | unique | tojson }}", "[1, 2]"),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        for (src, want) in [
            (
                "{{ [1] | map('lower') }}",
                "|map: only map(attribute=…) is supported",
            ),
            ("{{ [1] | map }}", "|map needs attribute="),
            ("{{ [1] | map(default=1) }}", "|map needs attribute="),
            (
                "{{ [1] | map(attribute='x', start=1) }}",
                "|map takes no argument `start`",
            ),
            (
                "{{ [{'a': 1}] | map(attribute='b', default=none) }}",
                "|map: attribute `b` of an item is undefined",
            ),
            (
                "{{ [{'a': 1}] | map(attribute='b') | tojson }}",
                "|map: attribute `b` of an item is undefined",
            ),
            ("{{ 5 | map(attribute='x') }}", "|map needs a list"),
            (
                "{{ [{'a': [1]}] | unique }}",
                r#"|unique: {"a":[1]} is not a value Python can hash"#,
            ),
            (
                "{{ [[1]] | unique }}",
                "|unique: [1] is not a value Python can hash",
            ),
            ("{{ none | unique }}", "|unique needs a list"),
        ] {
            let e = render_err(src, vars.clone());
            assert!(e.contains(want), "{src}: {e}");
        }
    }

    /// `list.count(x)` and `list.index(x)` are Python's: how many items are `== x`, and the first one's
    /// place, an error where there is none. Ling 3.3's chat template puts tool results in their calls'
    /// order with them.
    #[test]
    fn a_list_counts_and_finds_as_python_does() {
        let vars = json!({"l": ["a", 1, "b", 1.0, [2], "a"]});
        for (src, want) in [
            (
                "{{ l.count('a') }} {{ l.count(1) }} {{ l.count([2]) }} {{ l.count('z') }}",
                "2 2 1 0",
            ),
            (
                "{{ l.index('b') }} {{ l.index(1.0) }} {{ l.index([2]) }}",
                "2 1 4",
            ),
        ] {
            assert_eq!(render(src, vars.clone()), want, "{src}");
        }
        for (src, want) in [
            ("{{ l.index('z') }}", r#"index(): "z" is not in the list"#),
            ("{{ l.index('a', 1) }}", "index() takes at most 1 argument"),
            ("{{ l.count() }}", "count() takes a value"),
            ("{{ l.append('a') }}", "no method append()"),
        ] {
            let e = render_err(src, vars.clone());
            assert!(e.contains(want), "{src}: {e}");
        }
    }

    const ML4: &str = include_str!("../../serve/tests/fixtures/mistral-large4-chat-template.jinja");

    /// Mistral Large 4's chat template renders a tool round trip as the template writes it,
    /// derived by reading the template: the BOS; the system message in `[SYSTEM_PROMPT]`; the
    /// tools and the model settings (`reasoning_effort` defaults `high`) before the first user
    /// turn; the user turn in `[INST]`; the assistant call as `[TOOL_CALLS]name[ARGS]` with the
    /// arguments `tojson` writes (no call id, nothing between calls) and `eos_token` after the
    /// assistant turn; the tool result in `[TOOL_RESULTS]`. The arguments object reaches the
    /// template as the request gave it, its key order kept.
    #[test]
    fn ml4_template_renders_a_tool_round_trip() {
        let vars = json!({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            }}}],
            "messages": [
                {"role": "system", "content": "You are precise."},
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {
                        "name": "get_weather", "arguments": {"city": "Paris", "unit": "C"},
                    }},
                ]},
                {"role": "tool", "content": "18"},
            ],
        });
        assert_eq!(
            render(ML4, vars),
            "<s>[SYSTEM_PROMPT]You are precise.[/SYSTEM_PROMPT]\
             [AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \
             \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \
             \"unit\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS]\
             [MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]\
             [INST]Weather in Paris?[/INST]\
             [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"unit\": \"C\"}</s>\
             [TOOL_RESULTS]18[/TOOL_RESULTS]"
        );
    }

    /// The same template on an assistant turn with `reasoning_content` and chunked content: the
    /// reasoning becomes a leading thinking chunk joined to a copy of the content's chunks
    /// (`| list`, the template's other use), the chunks merge the text parts between them, and the
    /// thinking chunk renders its span with `closed` defaulted.
    #[test]
    fn ml4_template_joins_reasoning_into_chunked_content() {
        let vars = json!({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "tools": [{"type": "function", "function": {"name": "get_time", "parameters": {
                "type": "object", "properties": {},
            }}}],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant",
                 "reasoning_content": "thinking hard",
                 "content": [{"type": "text", "text": "part 1"}, {"type": "text", "text": "part 2"}],
                 "tool_calls": [{"type": "function", "function": {
                     "name": "get_time", "arguments": {},
                 }}]},
                {"role": "tool", "content": "done"},
            ],
        });
        assert_eq!(
            render(ML4, vars),
            "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_time\", \
             \"parameters\": {\"type\": \"object\", \"properties\": {}}}}][/AVAILABLE_TOOLS]\
             [MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]\
             [INST]hi[/INST][THINK]thinking hard[/THINK]part 1part 2\
             [TOOL_CALLS]get_time[ARGS]{}</s>[TOOL_RESULTS]done[/TOOL_RESULTS]"
        );
    }

    #[test]
    fn shared_json_ast_loop_analysis_and_utf8_tail_match() {
        // Large strings (>64 bytes) and objects share via V::Shared, while loop-free,
        // scalar-loop, neighbor-loop, and method-on-loop (`loop.get('previtem')`) all agree.
        let big = "αβγδ".repeat(32);
        let tpl = "{% for m in msgs %}{{ m.role }}:{{ m.text.startswith('αβ') }}:{{ m.text.endswith('γδ') }}{% if not loop.last %}|{% endif %}{% endfor %}\
                   #{% for m in msgs %}{{ loop.get('previtem').role if not loop.first else 'none' }},{{ loop.nextitem.role if not loop.last else 'none' }};{% endfor %}\
                   #{% for m in msgs %}{% for c in [msgs[loop.index0].role] %}{{ c }}{% endfor %}{% endfor %}";
        let got = render(
            tpl,
            json!({
                "msgs": [
                    {"role": "u", "text": big},
                    {"role": "a", "text": "plain"}
                ]
            }),
        );
        assert_eq!(got, "u:True:True|a:False:False#none,a;u,none;#ua");
    }
}
