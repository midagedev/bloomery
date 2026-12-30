//! The program's follow-ups of the choice scores: what a choice's decision says about itself
//! (`exact`, `tool`, its pointer), the label it reads, and the schemas no one row scores.

use std::sync::Arc;

use serde_json::{Value, json};

use super::super::{Fit, schema};
use super::*;
use crate::mock::{MockTokenizer, SPECIALS};

/// `schema` compiled in `style` over the byte-level mock, its constraint watched.
fn constraint(schema: &Value, style: Style) -> (Constraint, Arc<Vocab>) {
    let tok = MockTokenizer;
    let vocab = Arc::new(Vocab::read(&tok));
    let parts = schema::value(schema, style, "schema", Fit::Exact).unwrap();
    let prog = compile(&parts, &Env::new(&tok, &vocab)).unwrap();
    (
        Constraint::new(prog, Vec::new(), Vec::new(), Arc::clone(&vocab)),
        vocab,
    )
}

/// The refusal `checked_picks` gives `schema` in JSON, or its count.
fn checked(schema: &Value) -> Result<usize, PickError> {
    constraint(schema, Style::Json).0.checked_picks()
}

fn id(b: u8) -> u32 {
    u32::try_from(SPECIALS.len()).unwrap() + u32::from(b)
}

/// The decision a walk of `schema` makes at its first choice, over a row that raises `raised`
/// and holds -8 elsewhere.
fn first_decision(schema: &Value, raised: &[(u8, f32)]) -> Decision {
    let (c, _) = constraint(schema, Style::Json);
    let watch = Watch::default();
    let c = c.watched(&watch);
    let mut walk = Walk::new(&c, false);
    while walk.fixed_next() {
        walk.choose(&[]).unwrap();
    }
    let mut row = vec![-8.0f32; SPECIALS.len() + 256];
    for &(b, v) in raised {
        row[id(b) as usize] = v;
    }
    walk.choose_by(&row, &row, &mut Draw::Greedy).unwrap();
    let mut seen = watch.take();
    assert!(!seen.is_empty(), "the walk made a decision");
    seen.swap_remove(0)
}

fn enum_of(key: &str, options: &[&str]) -> Value {
    json!({"type": "object", "properties": {key: {"type": "string", "enum": options}},
           "required": [key]})
}

/// A decision says whether each option is one token after the lead they share: options of one
/// byte are, and the mock's multi-byte words are not, and two options that share a lead and part
/// at the next byte are, one token each after it.
#[test]
fn a_decision_says_whether_each_option_is_one_token() {
    let d = first_decision(&enum_of("label", &["A", "B", "C"]), &[(b'A', 1.0)]);
    assert!(d.exact && !d.tool, "{d:?}");
    let d = first_decision(&enum_of("label", &["billing", "other"]), &[(b'b', 1.0)]);
    assert!(!d.exact, "{d:?}");
    // `refund_` is the lead; `p` and `f` are one token each after it.
    let d = first_decision(&enum_of("label", &["refund_p", "refund_f"]), &[]);
    assert!(
        d.exact,
        "the row after the lead holds one token an option: {d:?}"
    );
    // One option of two tokens makes the whole choice inexact.
    let d = first_decision(&enum_of("label", &["A", "Bx"]), &[]);
    assert!(!d.exact, "{d:?}");
    // A boolean is `true` or `false`, several bytes in the mock.
    let d = first_decision(
        &json!({"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]}),
        &[],
    );
    assert!(!d.exact, "{d:?}");
}

/// The pointer of each choice: a key, a nested object's path, a name with `/` and `~` escaped
/// (RFC 6901), and two objects that each hold a `label` told apart.
#[test]
fn a_choice_has_the_json_pointer_of_its_property() {
    let nested = json!({"type": "object", "properties": {
        "a": {"type": "object", "properties": {"label": {"enum": ["x", "y"]}}, "required": ["label"]},
        "b": {"type": "object", "properties": {
            "note": {"enum": ["p", "q"]},
            "label": {"enum": ["x", "y"]}}, "required": ["note", "label"]},
        "a/b~c": {"enum": ["x", "y"]},
        "n": {"type": "integer", "enum": [1, 2]},
    }, "required": ["a", "b", "a/b~c", "n"]});
    let (c, _) = constraint(&nested, Style::Json);
    let watch = Watch::default();
    let c = c.watched(&watch);
    let mut walk = Walk::new(&c, false);
    let mut row = vec![-8.0f32; SPECIALS.len() + 256];
    row[id(b'x') as usize] = 1.0;
    row[id(b'1') as usize] = 1.0;
    while !walk.spent() {
        if walk.fixed_next() {
            walk.choose(&[]).unwrap();
        } else {
            walk.choose_by(&row, &row, &mut Draw::Greedy).unwrap();
        }
    }
    let fields: Vec<Option<String>> = watch
        .take()
        .iter()
        .map(|d| d.field.as_deref().map(str::to_owned))
        .collect();
    assert_eq!(
        fields,
        [
            Some("/a/label".to_owned()),
            Some("/b/note".to_owned()),
            Some("/b/label".to_owned()),
            Some("/a~1b~0c".to_owned()),
            Some("/n".to_owned()),
        ]
    );
}

/// A parameter of a chat format's markup is the root of the pointer, and an object a parameter
/// holds goes below it; a forced call's tool has no pointer.
#[test]
fn a_markup_parameter_is_the_root_of_its_pointer() {
    let text = |t: &str| Part::Text(t.to_owned());
    let pick = |a: &[&str]| {
        Part::Pick(
            a.iter()
                .map(|t| Alt {
                    text: (*t).to_owned(),
                    then: Vec::new(),
                })
                .collect(),
        )
    };
    let parts = vec![
        text("<tool_call>\n<function=f>\n<parameter=unit>\n"),
        pick(&["c", "f"]),
        text("\n</parameter>\n<parameter=meta>\n"),
        text("{"),
        text("\"kind\": "),
        text("\""),
        pick(&["x", "y"]),
        text("\""),
        text("}"),
        text("\n</parameter>\n<parameter=last>\n"),
        pick(&["p", "q"]),
    ];
    assert_eq!(
        pointers(&parts),
        [
            Some("/unit".to_owned()),
            Some("/meta/kind".to_owned()),
            Some("/last".to_owned())
        ]
    );
    // A wrapper's `"arguments": ` before the object is no key of it.
    let call = vec![
        text("<tool_call>\n{\"name\": \"f"),
        text("\", \"arguments\": "),
        text("{"),
        text("\"label\": "),
        text("\""),
        pick(&["x", "y"]),
        text("\""),
        text("}"),
        text("}\n</tool_call>"),
    ];
    assert_eq!(pointers(&call), [Some("/label".to_owned())]);
    // A choice no key leads to: a tool's name.
    assert_eq!(
        pointers(&[text("<tool_call>\n<function="), pick(&["a", "b"])]),
        [None]
    );
}

/// A forced call's choice of tools is a `tool` decision with no pointer, each tool's arguments
/// are a program of their own whose enum is a property of the arguments.
#[test]
fn the_choice_of_a_forced_calls_tools_is_a_tool_decision() {
    let tok = MockTokenizer;
    let vocab = Arc::new(Vocab::read(&tok));
    let alt = |name: &str, then: Vec<Part>| Alt {
        text: name.to_owned(),
        then,
    };
    let prog = compile(
        &[
            Part::Text("{\"name\": \"".to_owned()),
            Part::Pick(vec![
                alt("a", vec![Part::Text("\"}".to_owned())]),
                alt("b", vec![Part::Text("\"}".to_owned())]),
            ]),
        ],
        &Env::new(&tok, &vocab),
    )
    .unwrap();
    let watch = Watch::default();
    let c = Constraint::new(prog, Vec::new(), Vec::new(), vocab).watched(&watch);
    let mut walk = Walk::new(&c, false);
    while walk.fixed_next() {
        walk.choose(&[]).unwrap();
    }
    let mut row = vec![-8.0f32; SPECIALS.len() + 256];
    row[id(b'a') as usize] = 1.0;
    walk.choose_by(&row, &row, &mut Draw::Greedy).unwrap();
    let seen = watch.take();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].tool, "{:?}", seen[0]);
    assert_eq!(seen[0].field, None);
    assert_eq!(seen[0].label(0), "a");
}

/// A choice is the JSON string its escaped body spells only where the program writes the quotes
/// around it: a body that is raw markup text keeps its backslash.
#[test]
fn a_raw_body_is_not_unescaped() {
    assert_eq!(read_label("a\\\"x", true), "a\"x");
    assert_eq!(read_label("C:\\temp", false), "C:\\temp");
    assert_eq!(
        read_label("C:\\temp", true),
        "C:\temp",
        "the JSON reading is the tab"
    );
    assert_eq!(read_label("1", true), "1");
    // Through the compile: quotes written around the choice mark a JSON body, markup does not.
    let tok = MockTokenizer;
    let vocab = Arc::new(Vocab::read(&tok));
    let alts = |t: &[&str]| {
        Part::Pick(
            t.iter()
                .map(|t| Alt {
                    text: (*t).to_owned(),
                    then: Vec::new(),
                })
                .collect(),
        )
    };
    let labels = |parts: &[Part]| {
        let prog = compile(parts, &Env::new(&tok, &vocab)).unwrap();
        prog.steps
            .iter()
            .find_map(|s| match s {
                Step::Pick(t) => Some(t.labels.to_vec()),
                _ => None,
            })
            .unwrap()
    };
    let text = |t: &str| Part::Text(t.to_owned());
    assert_eq!(
        labels(&[
            text("{\"p\": "),
            text("\""),
            alts(&["C:\\\\temp", "D"]),
            text("\""),
            text("}")
        ]),
        ["C:\\temp", "D"]
    );
    assert_eq!(
        labels(&[
            text("<parameter=p>\n"),
            alts(&["C:\\temp", "D"]),
            text("\n</parameter>")
        ]),
        ["C:\\temp", "D"]
    );
}

/// Choices no one row scores are refused by the program's check, naming the construct found: an
/// optional property, an array, a nullable value and an enum inside an array or an optional
/// property. A schema with no choice is `Ok(0)` whatever else it holds.
#[test]
fn a_program_with_branches_is_refused_naming_the_construct() {
    let label = json!({"type": "string", "enum": ["a", "b"]});
    // `label` and `extra`'s properties, the extras required where `required` says.
    let object = |extra: Value, required: bool| {
        let mut props = json!({"label": label});
        props
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let mut need = vec!["label".to_owned()];
        if required {
            need.extend(extra.as_object().unwrap().keys().cloned());
        }
        json!({"type": "object", "properties": props, "required": need})
    };
    let refused = |schema: &Value| match checked(schema) {
        Err(PickError::Branches(found)) => found,
        other => panic!("{other:?}"),
    };
    assert_eq!(checked(&object(json!({}), true)), Ok(1));
    assert_eq!(
        refused(&object(json!({"note": {"type": "string"}}), false)),
        "an anyOf, a nullable value or an optional property beside the enum"
    );
    assert_eq!(
        refused(&object(
            json!({"tags": {"type": "array", "items": {"type": "string"}}}),
            true
        )),
        "an array beside the enum"
    );
    assert_eq!(
        refused(
            &json!({"type": "object", "properties": {"label": {"anyOf": [
            {"type": "string", "enum": ["a", "b"]}, {"type": "null"}]}}, "required": ["label"]})
        ),
        "an enum inside an anyOf, a nullable value or an optional property"
    );
    assert_eq!(
        refused(
            &json!({"type": "object", "properties": {"items": {"type": "array", "items": {
            "type": "object", "properties": {"kind": label}, "required": ["kind"]}}},
            "required": ["items"]})
        ),
        "an enum inside an array"
    );
    // No choice of two: a refusal of the enum's absence is the caller's, not a branch's.
    assert_eq!(
        checked(
            &json!({"type": "object", "properties": {"tags": {"type": "array",
            "items": {"type": "string"}}}, "required": ["tags"]})
        ),
        Ok(0)
    );
}

/// Whatever a call's format wraps the arguments in (`{"name": ..., "arguments": ` or
/// `"args":` around a JSON object, a header and a JSON body, a tag a parameter), the pointers
/// of the choices in its arguments start at the arguments: `/label`, `/meta/kind`.
#[test]
fn a_calls_pointers_are_relative_to_its_arguments_in_each_format() {
    use std::borrow::Cow;

    use crate::constrain::{Arg, CallMode, Fun, Takes};

    let label = json!({"type": "string", "enum": ["a", "b"]});
    let meta = json!({"type": "object", "properties": {"kind": {"type": "string",
        "enum": ["x", "y"]}}, "required": ["kind"]});
    let arg = |key: &'static str, schema: &Value| Arg {
        key,
        schema: Cow::Owned(schema.clone()),
        path: key.to_owned(),
        required: true,
        takes: Takes::Json,
        tagged: true,
        fit: Fit::Exact,
    };
    let funs = [Fun {
        name: "f",
        path: "f".to_owned(),
        args: vec![arg("label", &label), arg("meta", &meta)],
        others: None,
        loose: false,
        fit: Fit::Exact,
    }];
    let want = [Some("/label".to_owned()), Some("/meta/kind".to_owned())];
    for (format, call) in [
        ("hermes", crate::hermes::call_parts(&funs, CallMode::Forced)),
        ("ergo", crate::ergocall::call_parts(&funs, CallMode::Forced)),
        (
            "inkling",
            crate::inkling::call_parts(&funs, CallMode::Forced),
        ),
        (
            "mistral",
            crate::mistral::call_parts(&funs, CallMode::Forced),
        ),
        (
            "museatem",
            crate::museatem::call_parts(&funs, CallMode::Forced),
        ),
        (
            "erniexml",
            crate::erniexml::call_parts(&funs, CallMode::Forced),
        ),
    ] {
        let call = call.unwrap_or_else(|e| panic!("{format}: {}", e.message));
        assert_eq!(pointers(&call.parts), want, "{format}");
    }
}
