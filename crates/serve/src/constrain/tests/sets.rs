//! What a watched call's object takes beside its declared values: which names,
//! whose whitespace, how deep, and how many tools and members.

use std::fmt::Write as _;

use super::super::limits::PLACES_MAX;
use super::orders::read_under;
use super::widened::{WATCHED, asked, read_back, spaced, tools_of};
use super::*;

/// A tool set's constraint and the note on what it is not held to.
fn held(
    tok: &Arc<dyn Tokenizer>,
    format: ToolFormat,
    tools: &Value,
) -> (Option<Constraint>, Option<String>) {
    let vocab = Arc::new(Vocab::read(&**tok));
    let asked = asked((tok, &vocab), format, tools, "auto").expect("served");
    (asked.constraint, asked.unheld)
}

/// An argument as [`written_call`] writes it: its name, its value's text and
/// whether that is raw text.
type Written<'a> = (&'a str, &'a str, bool);

/// `check` of each of `formats`, side by side.
fn each<const N: usize>(formats: [ToolFormat; N], check: impl Fn(ToolFormat) + Sync) {
    std::thread::scope(|s| {
        let check = &check;
        let runs = formats.map(|format| s.spawn(move || check(format)));
        for run in runs {
            if let Err(e) = run.join() {
                std::panic::resume_unwind(e);
            }
        }
    });
}

/// Whether a watched call may write `text`, byte by byte.
fn takes(tok: &Arc<dyn Tokenizer>, c: &Constraint, text: &str) -> bool {
    let mut p = params(Some(c.clone()), ThinkEntry::Closed);
    p.n_predict = 4000;
    let text = format!("hi {text}");
    run_read(tok, &p, &ids(tok, &text)).0.content == text
}

/// A call writes each name once and all the required ones, a declared one or,
/// where the schema takes others, one it does not declare; between tags a name
/// is one or more characters without a `<`. Mutants: an undeclared name let end
/// as any text, and one read without those the call has written.
#[test]
fn a_call_writes_each_name_once_and_all_it_requires() {
    let tok = bytes_tok();
    let props = json!({"alpha": {"type": "string"}, "beta": {"type": "integer"},
        "gamma": {"type": "integer"}});
    let open = json!({"type": "object", "properties": props, "required": ["alpha"]});
    let mut closed = open.clone();
    closed["additionalProperties"] = json!(false);
    let (a, b, g) = (
        ("alpha", "x", true),
        ("beta", "1", false),
        ("gamma", "2", false),
    );
    each(WATCHED, |format| {
        let raw = matches!(
            format,
            ToolFormat::QwenXml(_)
                | ToolFormat::KvMarkup(_)
                | ToolFormat::Dsml(_)
                | ToolFormat::ErnieXml
        );
        // The members, and whether the open and the closed schema take them.
        let cases: [(&[Written<'_>], bool, bool); 12] = [
            (&[a], true, true),
            (&[a, b, g], true, true),
            (&[g, b, a], true, true),
            (&[b, a, g], true, true),
            // The required one is missing.
            (&[b, g], false, false),
            (&[], false, false),
            // A name twice.
            (&[a, b, b], false, false),
            (&[a, a], false, false),
            (
                &[a, ("zeta", "3", false), ("zeta", "4", false)],
                false,
                false,
            ),
            // Undeclared ones, one that begins a declared name and one that
            // goes on from it.
            (&[("zeta", "3", false), a, ("alp", "4", false)], true, false),
            (&[a, ("alphabet", "3", false)], true, false),
            (&[a, ("", "3", false)], !raw, false),
        ];
        for (parameters, takes_open) in [(&open, true), (&closed, false)] {
            let tools = tools_of(parameters);
            let (c, unheld) = held(&tok, format, &tools);
            assert_eq!(unheld, None, "{format:?}");
            let c = c.expect("held");
            for (members, in_open, in_closed) in cases {
                let mut text = written_call(format, "f", members);
                if members.is_empty() && matches!(format, ToolFormat::Dsml(_)) {
                    text = text.replace("\">\n</", "\">\n\n</");
                }
                let want = if takes_open { in_open } else { in_closed };
                assert_eq!(
                    takes(&tok, &c, &text),
                    want,
                    "{format:?} {parameters}: {text}"
                );
                if want {
                    let read = read_back(format, &tools, &text).unwrap_or_else(|e| panic!("{e}"));
                    let n = read.as_object().expect("arguments").len();
                    assert_eq!(n, members.len(), "{format:?}: {text}: {read}");
                }
            }
        }
    });
}

/// A name that a format's tags cannot hold leaves the request's calls unheld, with the name in
/// the note, for the scan reads what the model writes there; a format that writes the arguments
/// as JSON holds the call and takes it. Mutants: such a name passed over, which shuts the closed
/// object's call out and gives the open one's integer any text; one dropped where the tool has
/// more arguments than a walk may choose among.
#[test]
fn a_name_the_markup_cannot_hold_leaves_the_calls_unheld() {
    let tok = bytes_tok();
    each(WATCHED, |format| {
        let json = matches!(
            format,
            ToolFormat::Hermes | ToolFormat::Mistral | ToolFormat::Inkling | ToolFormat::ErgoCall
        );
        for name in ["a>b", "a<b", "a\"b", ""] {
            for (others, many) in [(false, 0), (true, 0), (false, PLACES_MAX)] {
                let mut props: Map<String, Value> = (0..many)
                    .map(|i| (format!("p{i}"), json!({"type": "integer"})))
                    .collect();
                props.insert(name.to_owned(), json!({"type": "integer"}));
                let tools = tools_of(&json!({"type": "object", "properties": props,
                    "required": [name], "additionalProperties": others}));
                let (c, unheld) = held(&tok, format, &tools);
                let case = format!("{format:?} {name:?} {others} {many}");
                assert_eq!(c.is_some(), json, "{case}: {unheld:?}");
                match c {
                    Some(c) => {
                        // A JSON string of a call spells `<` as its escape.
                        let text = written_call(format, "f", &[(name, "5", false)])
                            .replace("a<b", "a\\u003cb");
                        assert!(takes(&tok, &c, &text), "{case}: {text}");
                        let args = read_back(format, &tools, &text).expect("read");
                        assert_eq!(args, json!({ name: 5 }), "{case}");
                    }
                    None => {
                        let why = unheld.expect("a note");
                        assert!(
                            why.contains("not held to its tools' names or schemas")
                                && why.contains(&format!("{name:?} cannot stand")),
                            "{case}: {why}"
                        );
                    }
                }
            }
        }
    });
}

/// `v` as a pretty printer writes it, `step` a level.
fn pretty(v: &Value, step: &str) -> String {
    let mut out = Vec::new();
    let how = serde_json::ser::PrettyFormatter::with_indent(step.as_bytes());
    let mut to = serde_json::Serializer::with_formatter(&mut out, how);
    serde::Serialize::serialize(v, &mut to).expect("written");
    String::from_utf8(out).expect("text")
}

/// A model that writes its JSON over many lines is read as it is unwatched: no
/// value of it is left empty. Mutant: whitespace taken in no place, and the
/// object ends at its brace.
#[test]
fn json_over_many_lines_is_written_as_the_model_writes_it() {
    let tok = bytes_tok();
    let v = json!({"name": "a", "list": [1, {"deep": [[], {}, "x"]}], "n": -2.5,
        "more": {"k": null, "t": true}});
    let schema = json!({"type": "object", "properties": {"name": {"type": "string"},
        "list": {"type": "array"}, "n": {"type": "number"}}, "required": ["name"]});
    let args = json!({"v": v, "w": [1, 2]});
    let tools = tools_of(&json!({"type": "object", "properties": {
        "v": schema, "w": {"type": "array", "items": {"type": "integer"}, "minItems": 1}},
        "required": ["v"]}));
    each(WATCHED, |format| {
        let c = held(&tok, format, &tools).0.expect("held");
        for step in ["  ", "    ", "\t"] {
            let (v, w) = (pretty(&args["v"], step), pretty(&args["w"], step));
            let mut texts = vec![written_call(
                format,
                "f",
                &[("v", &v, false), ("w", &w, false)],
            )];
            // The arguments' own object too, where it is JSON.
            let short: Vec<(&str, String)> =
                ["v", "w"].iter().map(|k| (*k, spaced(&args[*k]))).collect();
            let short: Vec<(&str, &str, bool)> =
                short.iter().map(|(k, v)| (*k, v.as_str(), false)).collect();
            let text = written_call(format, "f", &short);
            if text.contains(&spaced(&args)) {
                texts.push(text.replace(&spaced(&args), &pretty(&args, step)));
            }
            for text in texts {
                let text = format!("hi {text}");
                let free = read_under(&tok, format, &tools, None, &text).1;
                assert_eq!(free, Ok(("f".to_owned(), args.clone())), "{format:?}");
                let (wrote, read) = read_under(&tok, format, &tools, Some(c.clone()), &text);
                assert_eq!(read, free, "{format:?}: {wrote}");
                assert_eq!(wrote, text, "{format:?}");
            }
        }
    });
}

/// A value goes no further down than the parsers read, whatever the schema says
/// of it: each depth a call may write is one the client is given. Mutant: no
/// bound on the values inside values, and the parser refuses the reply.
#[test]
fn a_value_is_no_deeper_than_the_parsers_read() {
    let tok = bytes_tok();
    let tools = tools_of(
        &json!({"type": "object", "properties": {"v": {"type": "array"},
        "o": {"type": "object"}}}),
    );
    each(WATCHED, |format| {
        let c = held(&tok, format, &tools).0.expect("held");
        for (name, open, core, close) in [("v", "[", "", "]"), ("o", "{\"k\": ", "1", "}")] {
            for levels in [40, 64, 70, 100, 124, 126, 128, 130, 400] {
                let v = format!("{}{core}{}", open.repeat(levels), close.repeat(levels));
                let text = written_call(format, "f", &[(name, &v, false)]);
                let whole = takes(&tok, &c, &text);
                assert!(whole || levels > 64, "{format:?}: {levels} of {open}");
                assert!(!whole || levels < 128, "{format:?}: {levels} of {open}");
                if whole && let Err(e) = read_back(format, &tools, &text) {
                    panic!("{format:?}: {levels} of {open}: {e}");
                }
            }
        }
    });
}

/// The depth a schema declares counts toward the parsers' too: under arrays or
/// objects declared any number of levels down, the values of any kind stop where a
/// deeper one would not be read, and one declared past that is any value from there
/// on. Mutants: a bound on the values of any kind alone, and the parser refuses 126
/// arrays, 70 of them declared; a schema read as if nothing stood around the
/// arguments, and 125 declared ones leave no room for a value in the last.
#[test]
fn a_declared_depth_counts_toward_what_the_parsers_read() {
    let tok = bytes_tok();
    each(WATCHED, |format| {
        for (declared, open, close) in [
            (1, "[", "]"),
            (70, "[", "]"),
            (125, "[", "]"),
            (140, "[", "]"),
            (90, "{\"k\": ", "}"),
        ] {
            let schema = (0..declared).fold(json!({}), |inner, _| match open {
                "[" => json!({"type": "array", "items": inner}),
                _ => json!({"type": "object", "properties": {"k": inner}}),
            });
            let tools = tools_of(&json!({"type": "object", "properties": {"v": schema}}));
            let c = held(&tok, format, &tools).0.expect("held");
            let deepest = 124.min(declared + 60);
            for (levels, core) in [(deepest, "1"), (125, "[]"), (126, "1"), (130, "1")] {
                let v = format!("{}{core}{}", open.repeat(levels), close.repeat(levels));
                let text = written_call(format, "f", &[("v", &v, false)]);
                let whole = takes(&tok, &c, &text);
                let under = format!("{format:?}: {levels} of {open} around {core:?}, {declared}");
                assert!(whole || levels > deepest, "{under} declared");
                if whole && let Err(e) = read_back(format, &tools, &text) {
                    panic!("{under} declared: {e}");
                }
            }
        }
    });
}

/// An integer is written in every spelling JSON has for one that the parsers
/// read, and no other number is. Mutant: the digits alone.
#[test]
fn an_integer_is_written_in_every_spelling_of_one() {
    let tok = bytes_tok();
    let tools = tools_of(&json!({"type": "object",
        "properties": {"v": {"type": "integer"}}, "required": ["v"]}));
    each(WATCHED, |format| {
        let c = held(&tok, format, &tools).0.expect("held");
        for (v, whole) in [
            ("0", true),
            ("-12", true),
            ("5.0", true),
            ("-7.0", true),
            ("1e3", true),
            ("2E+10", true),
            ("5.5", false),
            ("5.", false),
            ("5.00", false),
            ("1e-3", false),
            ("01", false),
            ("five", false),
            ("null", false),
        ] {
            let text = written_call(format, "f", &[("v", v, false)]);
            assert_eq!(takes(&tok, &c, &text), whole, "{format:?} {v}");
            if whole {
                let read = read_back(format, &tools, &text).expect("the parser reads it");
                assert_eq!(
                    read["v"].as_f64(),
                    v.parse::<f64>().ok(),
                    "{format:?} {v}: {read}"
                );
            }
        }
    });
}

/// `n` tools of `args` optional parameters.
fn many(n: usize, args: usize, schema: &Value) -> Value {
    let props: Map<String, Value> = (0..args)
        .map(|k| (format!("param_{k}"), schema.clone()))
        .collect();
    (0..n)
        .map(|i| {
            json!({"type": "function", "function": {"name": format!("do_thing_{i:04}"),
                "parameters": {"type": "object", "properties": props}}})
        })
        .collect()
}

/// A long list of tools, and a tool of many parameters, is held to its schemas
/// in every format, those that write a group of calls among them, and a call of
/// it is written in any order. Mutant: a set's members counted as branches of
/// their own.
#[test]
fn a_long_list_of_tools_is_held_in_every_format() {
    let tok = bytes_tok();
    let int = json!({"type": "integer"});
    let sets = [
        many(600, 3, &int),
        many(1000, 1, &int),
        many(1, super::super::limits::PLACES_MAX - 3, &int),
    ];
    for tools in &sets {
        let listed = tools.as_array().expect("tools");
        let name = listed[listed.len() - 1]["function"]["name"]
            .as_str()
            .expect("a name");
        let props = &listed[0]["function"]["parameters"]["properties"];
        let mut last: Vec<&str> = props
            .as_object()
            .expect("properties")
            .keys()
            .map(String::as_str)
            .collect();
        last.reverse();
        let members: Vec<(&str, &str, bool)> =
            last.iter().take(20).map(|k| (*k, "55", false)).collect();
        each(WATCHED, |format| {
            let (c, unheld) = held(&tok, format, tools);
            assert_eq!(unheld, None, "{format:?} {} tools", listed.len());
            let c = c.expect("held");
            let text = written_call(format, name, &members);
            assert!(takes(&tok, &c, &text), "{format:?}: {text}");
            let bad = text.replacen("55", "x", 1);
            assert!(!takes(&tok, &c, &bad), "{format:?}: {bad}");
        });
    }
}

/// A set whose schemas are past what a compile may tokenise is still held to
/// its tools' names: the program without the schemas is no wider than the one
/// with them, whatever the parameters are. Mutant: every parameter an option
/// beside the others, and the names are lost with the schemas.
#[test]
fn a_set_too_large_for_its_schemas_keeps_its_names() {
    let tok = bytes_tok();
    let words: Vec<String> = (0..1000).map(|i| format!("{i:040}")).collect();
    let mut tools = many(1, 500, &json!({"enum": words}));
    let other = &many(3, 1, &json!({"type": "integer"}))[2];
    tools.as_array_mut().expect("tools").push(other.clone());
    // One of each markup that writes the arguments apart.
    let apart = [
        QWEN,
        GLM,
        HY4,
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::ErnieXml,
    ];
    each(apart, |format| {
        let (c, unheld) = held(&tok, format, &tools);
        let unheld = unheld.expect("a request held to less is named");
        assert!(
            unheld.starts_with(
                "its tool calls are held to its tools' names and not to their schemas"
            ),
            "{format:?}: {unheld}"
        );
        let c = c.expect("the names are held");
        for (name, whole) in [
            ("do_thing_0000", true),
            ("do_thing_0002", true),
            ("do_it", false),
        ] {
            let text = written_call(format, name, &[("param_0", "7", false)]);
            assert_eq!(takes(&tok, &c, &text), whole, "{format:?}: {text}");
        }
    });
}

/// Tools whose `$ref`s write out to more schemas than one request holds are
/// held to the first of them, and to the names of the rest. Mutant: a bound a
/// tool alone, and 200 of them hold 200 times it.
#[test]
fn the_schemas_of_nested_refs_are_bounded_over_the_request() {
    let tok = bytes_tok();
    let mut defs = Map::new();
    for k in 0..9 {
        let next = json!({"$ref": format!("#/$defs/d{}", k + 1)});
        defs.insert(
            format!("d{k}"),
            json!({"type": "object",
            "properties": {"l": next, "r": next}, "additionalProperties": false}),
        );
    }
    defs.insert("d9".to_owned(), json!({"type": "integer"}));
    let tools: Value = (0..60)
        .map(|i| {
            json!({"type": "function", "function": {"name": format!("tool_{i:02}"),
                "parameters": {"type": "object", "$defs": defs,
                    "properties": {"root": {"$ref": "#/$defs/d0"}}}}})
        })
        .collect();
    each([ToolFormat::Hermes, QWEN, HY4], |format| {
        let (c, unheld) = held(&tok, format, &tools);
        let c = c.expect("held");
        let unheld = unheld.expect("a wider schema is named");
        assert!(
            unheld.contains("first at tools[") && unheld.contains("schemas"),
            "{unheld}"
        );
        let deep = |leaf: &str| {
            let mut v = String::new();
            let _ = write!(v, "{}{leaf}{}", "{\"l\": ".repeat(9), "}".repeat(9));
            v
        };
        for (name, leaf, whole) in [
            ("tool_00", "1", true),
            ("tool_00", "\"x\"", false),
            ("tool_59", "\"x\"", true),
            ("tool_60", "1", false),
        ] {
            let text = written_call(format, name, &[("root", &deep(leaf), false)]);
            assert_eq!(takes(&tok, &c, &text), whole, "{format:?} {name} {leaf}");
        }
    });
}
