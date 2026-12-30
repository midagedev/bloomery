//! The bounds of one request's schemas ([`super::super::limits`]): each is
//! reached and passed on a thread with the stack of the server's own, within a
//! time, so a walk that goes past its bound fails its test.

use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread;
use std::time::Duration;

use super::super::limits::{BRANCHES_MAX, DEPTH_MAX, ENUM_MAX, OPEN_MAX, PLACES_MAX, THREAD_STACK};
use super::super::{CallMode, Fun};
use super::*;

/// The longest one of these may take, unoptimised.
const WAIT: Duration = Duration::from_secs(120);

/// The field a reply's schema is.
const SCHEMA: &str = "response_format.json_schema.schema";

/// Runs `f` on a thread with the server's stack, for [`WAIT`] at most.
fn on_server_stack(f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = channel();
    let thread = thread::Builder::new()
        .stack_size(THREAD_STACK)
        .spawn(move || {
            f();
            tx.send(()).expect("the test waits");
        })
        .expect("a thread");
    match rx.recv_timeout(WAIT) {
        Ok(()) => thread.join().expect("the thread ends"),
        Err(RecvTimeoutError::Timeout) => panic!("not done after {WAIT:?}"),
        Err(RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(thread.join().expect_err("the thread panicked"))
        }
    }
}

/// What `body` asks for, `None` where it is served without a program.
fn asked(format: ToolFormat, body: &Value) -> Result<Option<Constraint>, Refusal> {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    request(
        body.as_object().expect("a body"),
        &Ask {
            tok: &*tok,
            vocab: &vocab,
            format,
            think: ThinkTags::THINK,
        },
    )
}

/// One tool `f` of `parameters`, and `more` fields.
fn tool_body(parameters: &Value, more: &Value) -> Value {
    let mut body = json!({"tools": [{"type": "function",
        "function": {"name": "f", "parameters": parameters}}]});
    let o = body.as_object_mut().expect("a body");
    o.extend(more.as_object().expect("fields").clone());
    body
}

/// The refusal of `body`, held to name `field` and to say `says`.
fn refused(format: ToolFormat, body: &Value, field: &str, says: &str) -> Refusal {
    let e = asked(format, body).expect_err("past a bound");
    assert_eq!(e.field.as_deref(), Some(field), "{e}");
    assert!(e.message.contains(says), "{says:?} in {e}");
    e
}

/// `c` writes `text` when the rows favour it, token by token to its end.
fn writes(c: &Constraint, text: &str) {
    let tok = bytes_tok();
    let want = tok.encode(text);
    let mut walk = Walk::new(c, false);
    let mut got = Vec::new();
    while !walk.spent() && got.len() <= want.len() {
        let (row, _) = row(&*tok, &want, got.len());
        got.push(walk.choose(&row).expect("the walk goes on"));
    }
    assert_eq!(tok.decode(&got), text);
}

fn served(schema: &Value) -> Constraint {
    asked(ToolFormat::Hermes, &schema_body(schema))
        .unwrap_or_else(|e| panic!("{e}"))
        .expect("a program")
}

/// How a definition holds the next one.
#[derive(Clone, Copy, Debug)]
enum Link {
    Ref,
    Items,
    Property,
    AnyOf,
    /// Thirty objects, one inside the other.
    Thick,
}

impl Link {
    fn around(self, next: Value) -> Value {
        match self {
            Link::Ref => next,
            Link::Items => json!({"type": "array", "items": next}),
            Link::Property => {
                json!({"type": "object", "properties": {"p": next}, "required": ["p"]})
            }
            Link::AnyOf => json!({"anyOf": [next, {"type": "null"}]}),
            Link::Thick => (0..30).fold(next, |s, _| Link::Property.around(s)),
        }
    }
}

/// An object whose property `a` leads through `n` definitions, each holding the
/// next by a `$ref` as `link` says of its index, to an integer.
fn chain(n: usize, link: impl Fn(usize) -> Link) -> Value {
    let mut defs = Map::new();
    for i in 0..n {
        let next = json!({"$ref": format!("#/$defs/d{}", i + 1)});
        defs.insert(format!("d{i}"), link(i).around(next));
    }
    defs.insert(format!("d{n}"), json!({"type": "integer"}));
    json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/d0"}},
        "required": ["a"], "$defs": defs})
}

/// A chain of `$ref`s of any length is refused by name before it is followed
/// past the bound: as a reply's schema, and as a tool's parameter whether the
/// call is forced, watched for or beside a JSON reply, in formats whose scan
/// reads the parameter's type and in one whose scan does not. Mutants: a
/// schema written out with no count of its open `$ref`s, or none of its nesting,
/// fails here; a type read with no depth, or by the scan alone, takes the
/// request.
#[test]
fn a_chain_of_refs_is_refused_by_name_at_any_length() {
    on_server_stack(|| {
        for n in [DEPTH_MAX, 4000, 25_000] {
            let deep = chain(n, |_| Link::Ref);
            let e = refused(
                ToolFormat::Hermes,
                &schema_body(&deep),
                SCHEMA,
                "the schema is too deeply nested once its $refs are written out (more than 128 \
                 $refs lead to one schema)",
            );
            assert!(e.outside_subset, "{e}");
            for format in [ToolFormat::Hermes, QWEN, GLM] {
                for more in [
                    json!({"tool_choice": "required"}),
                    json!({"tool_choice": "auto"}),
                    json!({"response_format": {"type": "json_object"}}),
                ] {
                    let e = refused(
                        format,
                        &tool_body(&deep, &more),
                        "tools[0].f.parameters.properties.a",
                        "more than 128 levels of $ref, anyOf, oneOf and allOf down",
                    );
                    assert!(!e.outside_subset, "no request is served with it: {e}");
                }
            }
        }
        // A chain through schemas that hold the next one, which a scan that
        // types the parameter need not follow.
        let deep = chain(4000, |_| Link::Items);
        for body in [
            schema_body(&deep),
            tool_body(&deep, &json!({"tool_choice": "required"})),
        ] {
            let e = asked(ToolFormat::Hermes, &body).expect_err("past the bound");
            assert!(e.outside_subset, "{e}");
            assert!(e.message.contains("is too deeply nested once"), "{e}");
        }
        // Few `$ref`s, each to a schema that nests deep itself.
        refused(
            ToolFormat::Hermes,
            &schema_body(&chain(100, |_| Link::Thick)),
            SCHEMA,
            "written out (the JSON parser reads 127 levels of arrays and objects)",
        );
        // A watched call of a chain writes any value where the chain goes past
        // the bound.
        let body = tool_body(&deep, &json!({"tool_choice": "auto"}));
        assert!(asked(QWEN, &body).expect("served").is_some());
        // A type read through anyOf as well as $ref.
        let deep = chain(25_000, |_| Link::AnyOf);
        let more = json!({"response_format": {"type": "json_object"}});
        refused(
            QWEN,
            &tool_body(&deep, &more),
            "tools[0].f.parameters.properties.a",
            "more than 128 levels",
        );
    });
}

/// A schema at the bounds compiles, and one step past either is refused: the
/// `$ref`s that lead to one schema, the nesting of what they write out in each
/// keyword that holds a schema, and both at once.
#[test]
fn a_schema_at_the_depth_bounds_compiles_on_the_servers_stack() {
    on_server_stack(|| {
        // The definitions at a bound, those just past it, and what each holds
        // the next by. The object around property `a` is two of the 127
        // levels and the integer at the chain's end is one; one more `$ref`
        // than definitions leads to that integer.
        type Shape = (usize, usize, fn(usize) -> Link);
        let shapes: [Shape; 5] = [
            (127, 128, |_| Link::Ref),
            (124, 125, |_| Link::Items),
            (62, 63, |_| Link::Property),
            (62, 63, |_| Link::AnyOf),
            // Two `$ref`s a level: near both bounds at once.
            (124, 126, |i| {
                if i % 2 == 0 {
                    Link::Ref
                } else {
                    Link::Property
                }
            }),
        ];
        for (n, past, link) in shapes {
            let at = chain(n, link);
            served(&at);
            let forced = tool_body(&at, &json!({"tool_choice": "required"}));
            for format in [ToolFormat::Hermes, QWEN] {
                let c = asked(format, &forced).unwrap_or_else(|e| panic!("{n}: {e}"));
                assert!(c.is_some(), "{n}");
            }
            let e = asked(ToolFormat::Hermes, &schema_body(&chain(past, link)))
                .expect_err("past a bound");
            assert!(
                e.message.contains("is too deeply nested once"),
                "{past} {:?}: {e}",
                link(1)
            );
        }
    });
}

/// The reads that say which parameters are strings share one budget: many
/// parameters over one wide definition are refused by name past it, and served
/// within it. Mutant: a read that charges nothing takes as long as it takes.
#[test]
fn the_reads_of_the_parameters_types_share_one_budget() {
    on_server_stack(|| {
        let wide = json!({"anyOf": vec![json!({"type": "integer"}); 20_000]});
        let tools = |n: usize| {
            let props: Map<String, Value> = (0..n)
                .map(|i| (format!("p{i}"), json!({"$ref": "#/$defs/wide"})))
                .collect();
            tool_body(
                &json!({"type": "object", "properties": props, "$defs": {"wide": wide}}),
                &json!({"response_format": {"type": "json_object"}}),
            )
        };
        let body = tools(100);
        asked(QWEN, &body).unwrap_or_else(|e| panic!("{e}"));
        drop(ParamKinds::of_tools(body.get("tools")));
        drop(ArgTypes::of_tools(body.get("tools")));
        let e = asked(QWEN, &tools(300)).expect_err("past the budget");
        assert!(!e.outside_subset, "{e}");
        assert!(
            e.message
                .contains("more than 4194304 steps to read which of their parameters are strings"),
            "{e}"
        );
        let field = e.field.as_deref().unwrap_or_default();
        assert!(
            field.starts_with("tools[0].f.parameters.properties.p"),
            "{field}"
        );
    });
}

/// An ordinary large schema is served whole: a 2,000-member enum, 500
/// properties all required, and 500 with one required.
#[test]
fn an_ordinary_large_schema_is_served() {
    on_server_stack(|| {
        let labels: Vec<String> = (0..2000).map(|i| format!("v{i:04}")).collect();
        let c = served(&json!({"type": "object", "required": ["k"],
            "properties": {"k": {"type": "string", "enum": labels}}}));
        writes(&c, r#"{"k": "v1999"}"#);
        let props: Map<String, Value> = (0..500)
            .map(|i| (format!("p{i}"), json!({"type": "integer"})))
            .collect();
        let names: Vec<&String> = props.keys().collect();
        let c = served(&json!({"type": "object", "properties": props, "required": names}));
        let all: Vec<String> = names.iter().map(|k| format!("\"{k}\": 7")).collect();
        writes(&c, &format!("{{{}}}", all.join(", ")));
        let c = served(&json!({"type": "object", "properties": props, "required": ["p0"]}));
        writes(&c, r#"{"p0": 1, "p250": 2, "p499": 3}"#);
        writes(&c, r#"{"p0": 1}"#);
    });
}

/// Each count is served at its bound and refused by name one past it.
/// Mutant: a bound's check removed.
#[test]
fn each_count_is_refused_by_name_one_past_its_bound() {
    let choice = |n: usize| {
        let labels: Vec<String> = (0..n).map(|i| format!("v{i:04}")).collect();
        json!({"type": "object", "required": ["k"], "properties": {"k": {"enum": labels}}})
    };
    let object = |n: usize| {
        let props: Map<String, Value> = (0..n)
            .map(|i| (format!("p{i}"), json!({"type": "integer"})))
            .collect();
        json!({"type": "object", "properties": props, "required": ["p0"]})
    };
    let consts = |n: usize| {
        let of: Vec<Value> = (0..n)
            .map(|i| json!({"const": format!("v{i:04}")}))
            .collect();
        json!({"type": "object", "required": ["k"], "properties": {"k": {"anyOf": of}}})
    };
    let tools = |n: usize| -> Vec<Value> {
        (0..n)
            .map(|i| json!({"type": "function", "function": {"name": format!("t{i:04}")}}))
            .collect()
    };
    on_server_stack(move || {
        writes(&served(&choice(ENUM_MAX)), r#"{"k": "v4095"}"#);
        refused(
            ToolFormat::Hermes,
            &schema_body(&choice(ENUM_MAX + 1)),
            &format!("{SCHEMA}.properties.k.enum"),
            "an enum of 4097 options is more than the 4096 this server serves in one",
        );
        // Its one required property is not counted.
        writes(
            &served(&object(BRANCHES_MAX + 1)),
            r#"{"p0": 1, "p7": 2, "p1024": 3}"#,
        );
        let e = refused(
            ToolFormat::Hermes,
            &schema_body(&object(BRANCHES_MAX + 2)),
            SCHEMA,
            "an object of 1025 optional properties is more than the 1024 this server serves in one",
        );
        assert!(e.outside_subset, "{e}");
        let mut all = object(2 * BRANCHES_MAX);
        let names: Vec<String> = (0..2 * BRANCHES_MAX).map(|i| format!("p{i}")).collect();
        all["required"] = json!(names);
        served(&all);
        writes(&served(&consts(BRANCHES_MAX)), r#"{"k": "v1023"}"#);
        refused(
            ToolFormat::Hermes,
            &schema_body(&consts(BRANCHES_MAX + 1)),
            &format!("{SCHEMA}.properties.k.anyOf"),
            "an anyOf of 1025 schemas is more than the 1024 this server serves in one",
        );
        let body = json!({"tool_choice": "required", "tools": tools(BRANCHES_MAX)});
        let c = asked(ToolFormat::Hermes, &body).unwrap_or_else(|e| panic!("{e}"));
        assert!(c.is_some());
        let body = json!({"tool_choice": "required", "tools": tools(BRANCHES_MAX + 1)});
        refused(
            ToolFormat::Hermes,
            &body,
            "tools",
            "1025 tools are more than the 1024 a call this server constrains may choose among",
        );
        // Where the model chooses, the request is served and no program holds
        // its call.
        let body = json!({"tool_choice": "auto", "tools": tools(BRANCHES_MAX + 1)});
        assert!(asked(ToolFormat::Hermes, &body).expect("served").is_none());
    });
}

/// The schemas of an `anyOf` that begin alike up to a free string are counted
/// at any depth and refused by name past the bound; those a constant tells
/// apart before their strings are not. Mutants: the check removed, or first
/// texts read no further than an object's brace.
#[test]
fn schemas_that_begin_alike_are_refused_past_the_strings_open_at_once() {
    let strings = |n: usize| -> Vec<Value> {
        (1..=n)
            .map(|i| json!({"type": "string", "maxLength": i}))
            .collect()
    };
    let one = |of: Value| json!({"type": "object", "properties": {"k": of}, "required": ["k"]});
    let tagged = |n: usize, tag_first: bool| -> Vec<Value> {
        (0..n)
            .map(|i| {
                let tag = json!({"const": format!("v{i:04}")});
                let text = json!({"type": "string"});
                let props = if tag_first {
                    json!({"tag": tag, "text": text})
                } else {
                    json!({"text": text, "tag": tag})
                };
                json!({"type": "object", "properties": props, "required": ["tag", "text"]})
            })
            .collect()
    };
    on_server_stack(move || {
        let says = "free strings and numbers of the schema can be open at once, more than the 64";
        let c = served(&one(json!({"anyOf": strings(OPEN_MAX)})));
        writes(&c, r#"{"k": "abc"}"#);
        let past = [
            json!({"anyOf": strings(OPEN_MAX + 1)}),
            // Split over two forks, one inside the other.
            json!({"anyOf": [{"anyOf": strings(OPEN_MAX)}, {"type": "string"}]}),
            json!({"type": "array", "items": {"anyOf": strings(OPEN_MAX + 1)}}),
            json!({"anyOf": tagged(OPEN_MAX + 1, false)}),
        ];
        for of in past {
            let e = refused(
                ToolFormat::Hermes,
                &schema_body(&one(of.clone())),
                SCHEMA,
                says,
            );
            assert!(e.outside_subset && e.message.contains("up to 65 "), "{e}");
            // A forced call's refusal names the tool; a watched call is held to
            // the tool's name, its arguments any object.
            let parameters = one(of);
            let body = tool_body(&parameters, &json!({"tool_choice": "required"}));
            refused(ToolFormat::Hermes, &body, "tools[0].f.parameters", says);
            let body = tool_body(&parameters, &json!({"tool_choice": "auto"}));
            assert!(asked(ToolFormat::Hermes, &body).expect("served").is_some());
        }
        let c = served(&one(json!({"anyOf": tagged(500, true)})));
        writes(&c, r#"{"k": {"tag": "v0499", "text": "abc"}}"#);
    });
}

/// Forks inside forks are counted together: two that each hold as many options
/// as one may are refused by name where they stand side by side.
#[test]
fn places_that_stand_side_by_side_are_counted_together() {
    let consts = |at: usize, n: usize| -> Vec<Value> {
        (at..at + n)
            .map(|i| json!({"const": format!("v{i:04}")}))
            .collect()
    };
    on_server_stack(move || {
        let two = |n: usize| {
            json!({"type": "object", "required": ["k"], "properties": {"k": {"anyOf": [
                {"anyOf": consts(0, 1000)}, {"anyOf": consts(1000, n)}]}}})
        };
        let last = PLACES_MAX - 1000;
        writes(&served(&two(last)), r#"{"k": "v1535"}"#);
        refused(
            ToolFormat::Hermes,
            &schema_body(&two(last + 1)),
            SCHEMA,
            "up to 1537 options of the schema can be open at once, more than the 1536",
        );
    });
}

/// A forced call among several tools is refused by the name of the one that is
/// past a bound, wherever it stands in the list. Mutant: a refusal that always
/// names the tools.
#[test]
fn a_forced_call_names_the_tool_it_is_refused_for() {
    let tools = |parameters: Vec<Value>| -> Value {
        let tools: Vec<Value> = parameters
            .iter()
            .enumerate()
            .map(|(i, p)| {
                json!({"type": "function",
                    "function": {"name": format!("t{i}"), "parameters": p}})
            })
            .collect();
        json!({"tool_choice": "required", "tools": tools})
    };
    let one = |of: Value| json!({"type": "object", "properties": {"k": of}, "required": ["k"]});
    on_server_stack(move || {
        let plain = one(json!({"type": "string"}));
        let wide = one(json!({"anyOf": vec![json!({"type": "string"}); OPEN_MAX + 1]}));
        for at in 0..3 {
            let mut of = vec![plain.clone(); 3];
            of[at] = wide.clone();
            refused(
                ToolFormat::Hermes,
                &tools(of),
                &format!("tools[{at}].t{at}.parameters"),
                "can be open at once, more than the 64",
            );
        }
    });
}

/// A schema at every width at once is walked to its end on the server's stack:
/// the strings open together, each followed by every optional property.
#[test]
fn a_schema_at_every_width_is_walked_to_its_end() {
    on_server_stack(|| {
        let strings: Vec<Value> = (0..OPEN_MAX)
            .map(|i| json!({"type": "string", "maxLength": 8 + i}))
            .collect();
        let mut props = Map::new();
        props.insert("s".to_owned(), json!({"anyOf": strings}));
        for i in 1..BRANCHES_MAX {
            props.insert(format!("p{i}"), json!({"type": "integer"}));
        }
        let c = served(&json!({"type": "object", "properties": props, "required": ["s"]}));
        writes(&c, r#"{"s": "hello", "p5": 1, "p1023": 2}"#);
    });
}

/// A block of calls that may go on holds the call once, the first and each after
/// it, however many functions it may name. Mutant: the next call built beside
/// the first.
#[test]
fn a_watched_block_holds_its_next_call_once() {
    let names = ["a", "b", "c"];
    let funs = || -> Vec<Fun<'_>> {
        names
            .iter()
            .map(|name| Fun {
                name,
                path: (*name).to_owned(),
                args: Vec::new(),
                others: None,
                loose: false,
                fit: Fit::Exact,
            })
            .collect()
    };
    for format in [
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
        ToolFormat::ErnieXml,
        HY4,
        HY41,
    ] {
        let call = format
            .call_parts(&funs(), CallMode::Watched)
            .unwrap_or_else(|e| panic!("{e}"));
        let [.., Part::Run(first), Part::Rep { more, .. }] = call.parts.as_slice() else {
            panic!("{format:?}: a call and those after it");
        };
        let [Part::Any(alts)] = &first[..] else {
            panic!("{format:?}: a choice of functions");
        };
        assert_eq!(alts.len(), names.len(), "{format:?}");
        assert!(
            matches!(more.last(), Some(Part::Run(next)) if Arc::ptr_eq(first, next)),
            "{format:?}"
        );
    }
}
