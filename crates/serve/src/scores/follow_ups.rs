//! The follow-ups of the choice scores' review: what an entry says about itself (`exact`, `kind`,
//! its JSON pointer), the shapes refused before the engine runs, the routes that cannot return
//! scores, a raw-markup option, the instruments of the decision count and of non-finite rows.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use super::tests::{
    Counting, LABELS, chat, close, label_rows, n_vocab, options, post, qwen_config, schema_of,
    share,
};
use super::{ChoiceScores, ScoreError, decisions_made};
use crate::api::systemone::tests::{Rows, Rule, first};
use crate::api::testserve::{roundtrip, spawn_with};
use crate::constrain::{Decision as Picked, Kid};
use crate::genloop::Jump;

/// A server over [`Rows`] of `rules` that counts the engine's calls, and one POST: the status, the
/// JSON body and the `(next, prefill)` calls the engine saw.
fn counted(
    config: crate::api::ServerConfig,
    rules: &[Rule],
    path: &str,
    body: &Value,
) -> (u16, Value, (usize, usize)) {
    let (nexts, prefills) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let engine = Counting {
        rows: Rows::new(rules),
        nexts: Arc::clone(&nexts),
        prefills: Arc::clone(&prefills),
    };
    let (addr, _state, _end) = spawn_with(Box::new(engine), config, None);
    let (status, text) = roundtrip(addr, "POST", path, &[], &body.to_string());
    let v = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    (
        status,
        v,
        (
            nexts.load(Ordering::SeqCst),
            prefills.load(Ordering::SeqCst),
        ),
    )
}

/// The three single-letter options and their row after `"label": "`.
fn letter_rows(logits: [f32; 3]) -> Vec<Rule> {
    vec![(
        "\"label\": \"".into(),
        vec![
            (first("A"), logits[0]),
            (first("B"), logits[1]),
            (first("C"), logits[2]),
            (first("zzz"), 2.0),
        ],
    )]
}

/// Single-token options are `exact`, with `p` the label's probability among the labels and
/// `mass` the share of the whole row the labels hold; words of several tokens are not, and the
/// entry says `kind: "enum"` and the property's JSON pointer in both.
#[test]
fn an_entry_says_whether_it_is_exact_and_what_it_is() {
    let logits = [3.0f32, 1.0, 0.0];
    let (status, got) = post(
        &letter_rows(logits),
        "/v1/chat/completions",
        &chat(
            &schema_of("label", &["A", "B", "C"]),
            json!({"scores": true}),
        ),
    );
    assert_eq!(status, 200, "{got}");
    let e = &got["choices"][0]["scores"][0];
    assert_eq!(e["exact"], true, "{e}");
    assert_eq!(
        (&e["kind"], &e["field"]),
        (&json!("enum"), &json!("/label"))
    );
    assert_eq!(e["picked"], "A", "{e}");
    let labels: Vec<String> = options(e).into_iter().map(|o| o.0).collect();
    assert_eq!(labels, ["A", "B", "C"]);
    close(
        &e["mass"],
        share(&logits.map(f64::from), &[2.0], n_vocab()),
        "mass",
    );
    let (_, words) = post(
        &label_rows([3.0, 1.0, 0.0]),
        "/v1/chat/completions",
        &chat(&schema_of("label", &LABELS), json!({"scores": true})),
    );
    assert_eq!(words["choices"][0]["scores"][0]["exact"], false, "{words}");
}

/// Two objects that each hold a `label` are two entries with their own pointers, and a name with
/// `/` and `~` is escaped as RFC 6901 says.
#[test]
fn the_field_is_a_json_pointer_down_nested_objects() {
    let one = json!({"type": "string", "enum": ["A", "B"]});
    let schema = json!({"type": "object", "properties": {
        "ticket": {"type": "object", "properties": {"label": one}, "required": ["label"]},
        "user": {"type": "object", "properties": {"label": one}, "required": ["label"]},
        "a/b~c": one,
    }, "required": ["ticket", "user", "a/b~c"]});
    let rows: Vec<Rule> = ["\"label\": \"", "\"a/b~c\": \""]
        .iter()
        .map(|t| ((*t).to_owned(), vec![(first("A"), 1.0), (first("B"), 0.0)]))
        .collect();
    let (status, got) = post(
        &rows,
        "/v1/chat/completions",
        &chat(&schema, json!({"scores": true})),
    );
    assert_eq!(status, 200, "{got}");
    let fields: Vec<&str> = got["choices"][0]["scores"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["field"].as_str().unwrap())
        .collect();
    assert_eq!(
        fields,
        ["/ticket/label", "/user/label", "/a~1b~0c"],
        "{got}"
    );
}

/// A schema whose choices no one row scores is refused before the engine runs, each shape by
/// name with the construct found: an optional property, an array, a nullable value, an enum in an
/// array, and a nullable enum that also asks for `logprobs` (the step arm).
#[test]
fn a_schema_with_branches_is_refused_before_the_engine_runs() {
    let label = json!({"type": "string", "enum": ["A", "B"]});
    let with = |extra: Value, required: &[&str]| {
        let mut props = json!({"label": label});
        props
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let mut need = vec!["label"];
        need.extend_from_slice(required);
        json!({"type": "object", "properties": props, "required": need})
    };
    let shapes = [
        (
            "optional property",
            with(json!({"note": {"type": "string"}}), &[]),
            json!({}),
            "optional property",
        ),
        (
            "array beside the enum",
            with(
                json!({"tags": {"type": "array", "items": {"type": "string"}}}),
                &["tags"],
            ),
            json!({}),
            "an array beside the enum",
        ),
        (
            "nullable enum",
            json!({"type": "object", "properties": {"label": {"anyOf": [label, {"type": "null"}]}},
                   "required": ["label"]}),
            json!({}),
            "anyOf",
        ),
        (
            "nullable enum with logprobs",
            json!({"type": "object", "properties": {"label": {"anyOf": [label, {"type": "null"}]}},
                   "required": ["label"]}),
            json!({"logprobs": true}),
            "anyOf",
        ),
        (
            "enum in an array",
            json!({"type": "object", "properties": {"items": {"type": "array", "items": {
                "type": "object", "properties": {"kind": label}, "required": ["kind"]}}},
                   "required": ["items"]}),
            json!({}),
            "an enum inside an array",
        ),
    ];
    for (name, schema, extra, found) in shapes {
        let mut extra = extra;
        extra["scores"] = json!(true);
        let (status, v, calls) = counted(
            crate::api::testserve::mock_config(),
            &letter_rows([3.0, 1.0, 0.0]),
            "/v1/chat/completions",
            &chat(&schema, extra),
        );
        assert_eq!(status, 400, "{name}: {v}");
        assert_eq!(v["error"]["type"], "scores_not_one_pick", "{name}: {v}");
        assert_eq!(v["error"]["param"], "scores", "{name}: {v}");
        let m = v["error"]["message"].as_str().unwrap();
        assert!(m.contains(found), "{name}: {m}");
        assert_eq!(calls, (0, 0), "{name}: refused before the engine ran");
        // The same request without `scores` is served.
        let (status, v, _) = counted(
            crate::api::testserve::mock_config(),
            &letter_rows([3.0, 1.0, 0.0]),
            "/v1/chat/completions",
            &chat(&schema, json!({})),
        );
        assert_eq!(status, 200, "{name}: {v}");
    }
}

/// The schema the feature is for, a reason, a label and a confidence beside each other, is one
/// entry and served.
#[test]
fn a_reason_a_label_and_a_confidence_are_one_entry() {
    let schema = json!({"type": "object", "properties": {
        "label": {"type": "string", "enum": ["A", "B", "C"]},
        "confidence": {"type": "integer", "enum": [0, 1]},
    }, "required": ["label", "confidence"]});
    let mut rows = letter_rows([3.0, 1.0, 0.0]);
    rows.push((
        "\"confidence\": ".into(),
        vec![(first("0"), 0.0), (first("1"), 2.0)],
    ));
    let (status, got, _) = counted(
        crate::api::testserve::mock_config(),
        &rows,
        "/v1/chat/completions",
        &chat(&schema, json!({"scores": true})),
    );
    assert_eq!(status, 200, "{got}");
    let scores = got["choices"][0]["scores"].as_array().unwrap();
    let fields: Vec<&str> = scores
        .iter()
        .map(|e| e["field"].as_str().unwrap())
        .collect();
    assert_eq!(fields, ["/label", "/confidence"], "{got}");
    assert_eq!(scores[1]["exact"], true, "{got}");
}

/// An option written raw in a chat format's markup is scored and named as it is written: its
/// backslash is not an escape.
#[test]
fn a_raw_markup_option_is_not_unescaped() {
    let options_in = ["C:\\temp", "D:\\data"];
    let rows: Vec<Rule> = vec![(
        "<parameter=label>\n".into(),
        vec![(first("C"), 2.0), (first("D"), 0.0)],
    )];
    let body = json!({
        "model": "m", "max_tokens": 200, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "classify", "description": "Classify",
                   "input_schema": schema_of("label", &options_in)}],
        "tool_choice": {"type": "tool", "name": "classify"},
        "scores": true,
    });
    let (status, got, _) = counted(qwen_config(), &rows, "/v1/messages", &body);
    assert_eq!(status, 200, "{got}");
    assert_eq!(
        got["content"][0]["input"],
        json!({"label": "C:\\temp"}),
        "{got}"
    );
    let e = &got["scores"][0];
    assert_eq!(e["picked"], "C:\\temp", "{e}");
    let labels: Vec<String> = options(e).into_iter().map(|o| o.0).collect();
    assert_eq!(labels, options_in, "{e}");
    assert_eq!(e["field"], "/label", "{e}");
}

/// The choice among a forced call's tools is the first entry, `kind: "tool"` with `field: null`,
/// and the enum entries after it keep their order.
#[test]
fn a_forced_calls_tool_is_a_tool_entry_before_the_enum_entries() {
    let tool = |name: &str| json!({"name": name, "description": name, "input_schema": schema_of("label", &LABELS)});
    let rows: Vec<Rule> = vec![
        (
            "<function=".into(),
            vec![(first("sort"), 2.0), (first("tag"), 0.0)],
        ),
        (
            "<parameter=label>\n".into(),
            vec![
                (first("billing"), 0.0),
                (first("technical"), 3.0),
                (first("other"), 1.0),
            ],
        ),
    ];
    let body = json!({
        "model": "m", "max_tokens": 300, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool("sort"), tool("tag")],
        "tool_choice": {"type": "any"},
        "scores": true,
    });
    let (status, got, _) = counted(qwen_config(), &rows, "/v1/messages", &body);
    assert_eq!(status, 200, "{got}");
    let scores = got["scores"].as_array().unwrap();
    assert_eq!(scores.len(), 2, "{got}");
    assert_eq!(
        (
            &scores[0]["kind"],
            &scores[0]["field"],
            &scores[0]["picked"]
        ),
        (&json!("tool"), &Value::Null, &json!("sort")),
        "{got}"
    );
    assert_eq!(
        (
            &scores[1]["kind"],
            &scores[1]["field"],
            &scores[1]["picked"]
        ),
        (&json!("enum"), &json!("/label"), &json!("technical")),
        "{got}"
    );
}

/// A route that cannot return scores answers a 400 naming it, and one that reads the same body
/// without asking for scores, or for none, is served as before.
#[test]
fn a_route_that_cannot_return_scores_refuses_the_field_by_name() {
    let schema = schema_of("label", &["A", "B"]);
    for path in [
        "/completion",
        "/v1/completions",
        "/v1/responses",
        "/responses",
    ] {
        let body = if path.ends_with("responses") {
            json!({"input": "hi", "scores": true})
        } else {
            json!({"prompt": "hi", "n_predict": 4, "scores": true})
        };
        let (status, v, calls) = counted(crate::api::testserve::mock_config(), &[], path, &body);
        assert_eq!(status, 400, "{path}: {v}");
        assert_eq!(
            v["error"]["type"], "scores_unsupported_route",
            "{path}: {v}"
        );
        assert_eq!(v["error"]["param"], "scores", "{path}: {v}");
        let m = v["error"]["message"].as_str().unwrap();
        assert!(m.contains(path), "{path}: {m}");
        assert_eq!(calls, (0, 0), "{path}: refused before the engine ran");
        // Off, null, or a prompt that merely says the word, reaches the route.
        for ok in [
            json!({"scores": false}),
            json!({"scores": null}),
            json!({"note": "the \"scores\" of a game"}),
        ] {
            let mut body = if path.ends_with("responses") {
                json!({"input": "hi", "max_output_tokens": 16})
            } else {
                json!({"prompt": "hi", "n_predict": 4})
            };
            body.as_object_mut()
                .unwrap()
                .extend(ok.as_object().unwrap().clone());
            let (status, v, _) = counted(crate::api::testserve::mock_config(), &[], path, &body);
            assert_eq!(status, 200, "{path} {body}: {v}");
        }
    }
    // The routes that return scores take the field.
    let (status, v) = post(
        &letter_rows([3.0, 1.0, 0.0]),
        "/v1/chat/completions",
        &chat(
            &schema_of("label", &["A", "B", "C"]),
            json!({"scores": true}),
        ),
    );
    assert_eq!(status, 200, "{v}");
    // And a request that counts the same body's tokens is not refused for it.
    let (status, v) = post(
        &[],
        "/v1/chat/completions/input_tokens",
        &chat(&schema, json!({"scores": true})),
    );
    assert_eq!(status, 200, "{v}");
}

/// The reply ends before the decision when `max_tokens` is spent in the text that comes first:
/// `scores` is the empty list, nothing was decided. A decision made and the reply cut after it
/// keeps its entry.
#[test]
fn a_reply_cut_before_the_decision_has_no_entries_and_one_cut_after_it_has_one() {
    let run = |max_tokens: u32| {
        let (status, v) = post(
            &letter_rows([3.0, 1.0, 0.0]),
            "/v1/chat/completions",
            &chat(
                &schema_of("label", &["A", "B", "C"]),
                json!({"scores": true, "max_tokens": max_tokens}),
            ),
        );
        assert_eq!(status, 200, "{v}");
        v
    };
    // `{"label": "` is eleven tokens in the mock; the decision is the twelfth.
    let before = run(5);
    assert_eq!(before["choices"][0]["finish_reason"], "length", "{before}");
    assert_eq!(before["choices"][0]["scores"], json!([]), "{before}");
    let after = run(12);
    assert_eq!(after["choices"][0]["finish_reason"], "length", "{after}");
    assert_eq!(after["choices"][0]["scores"][0]["picked"], "A", "{after}");
}

fn jump(arm: bool, decisions: usize) -> Jump {
    Jump {
        arm,
        decisions,
        ..Jump::default()
    }
}

/// The decisions the walk made are counted on the jump arm and on the step arm alike, and
/// where no count is kept the picks recorded are the count: a pick among branches is the
/// difference that refuses a reply. Counting on the jump arm only is the review's mutant: a
/// request that reads every row would pass with fewer entries than it decided.
#[test]
fn the_decision_count_is_read_on_either_arm() {
    assert_eq!(decisions_made(Some(&jump(true, 3)), 2), 3);
    assert_eq!(decisions_made(Some(&jump(false, 3)), 2), 3);
    assert_eq!(decisions_made(None, 2), 2);
}

fn pick(logits: &[f32], lse: Option<f32>) -> Picked {
    Picked {
        kids: logits
            .iter()
            .enumerate()
            .map(|(k, &logit)| Kid {
                id: u32::try_from(k).unwrap() + 10,
                logit,
                option: Some(k),
            })
            .collect(),
        picked: 10,
        labels: ["a", "b"][..logits.len()]
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        field: Some("/q".into()),
        lse,
        exact: true,
        tool: false,
    }
}

/// A logit that is not a finite number, NaN or either infinity, is an error naming the option,
/// and so is a row sum that is not; a decision with no sum recorded is its own error.
#[test]
fn an_entry_of_a_non_finite_row_or_a_decision_without_mass_is_an_error() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let p = pick(&[1.0, bad], Some(2.0));
        let e = ChoiceScores::of(&p, 2).unwrap().entry().unwrap_err();
        assert_eq!(
            e,
            ScoreError::NonFinite {
                what: "the logit of \"b\"".to_owned()
            },
            "{bad}"
        );
        let p = pick(&[1.0, 0.0], Some(bad));
        let e = ChoiceScores::of(&p, 2).unwrap().entry().unwrap_err();
        assert_eq!(
            e,
            ScoreError::NonFinite {
                what: "the row's log-sum-exp".to_owned()
            },
            "{bad}"
        );
    }
    let p = pick(&[1.0, 0.0], None);
    assert_eq!(
        ChoiceScores::of(&p, 2).unwrap().entry().unwrap_err(),
        ScoreError::NoMass
    );
    // The same decision with a finite row is an entry.
    let p = pick(&[1.0, 0.0], Some(2.0));
    assert!(ChoiceScores::of(&p, 2).unwrap().entry().is_ok());
}

/// A model that cannot evaluate the decision (a NaN in an option's logit, an infinity anywhere
/// in the row) is a 500 naming the decision, never a `null` in the entry.
#[test]
fn a_non_finite_row_is_a_server_error_naming_the_decision() {
    for (what, row, named) in [
        (
            "NaN at an option",
            vec![(first("A"), f32::NAN), (first("B"), 0.0), (first("C"), 0.0)],
            "the logit of",
        ),
        (
            "an infinity outside the options",
            vec![
                (first("A"), 1.0),
                (first("B"), 0.0),
                (first("zzz"), f32::INFINITY),
            ],
            "log-sum-exp",
        ),
    ] {
        let rules: Vec<Rule> = vec![("\"label\": \"".into(), row)];
        let (status, v) = post(
            &rules,
            "/v1/chat/completions",
            &chat(
                &schema_of("label", &["A", "B", "C"]),
                json!({"scores": true}),
            ),
        );
        assert_eq!(status, 500, "{what}: {v}");
        let m = v["error"]["message"].as_str().unwrap();
        assert!(
            m.contains("scores of decision 0") && m.contains(named),
            "{what}: {m}"
        );
    }
}
