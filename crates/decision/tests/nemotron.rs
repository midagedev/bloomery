//! Nemotron 3.5 Decision's prompts against the release's own `prepare_decisions`
//! (`tools/ref/nemotron_decision_ref.py`): `$BLOOMERY_DATA/nemotron-decision/` holds
//! `reference.jsonl` (each request with the ids of every read and the label ids) and `cut.gguf`,
//! the metadata of a published GGUF over an output head cut to 32 values of zeros.

use std::path::PathBuf;

use decision::json::{self, Json};
use decision::nemotron::Model;
use gguf::Split;
use tokenizer::Tokenizer;

fn data() -> PathBuf {
    PathBuf::from(std::env::var("BLOOMERY_DATA").unwrap_or_else(|_| "/root/bloomery-data".into()))
        .join("nemotron-decision")
}

fn open() -> (Model, Tokenizer) {
    let path = data().join("cut.gguf");
    let split = Split::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tokenizer = Tokenizer::from_gguf(&path).expect("the tokenizer");
    (
        Model::open(&split, &tokenizer).expect("the model"),
        tokenizer,
    )
}

fn ids(v: &Json) -> Vec<u32> {
    let Json::Array(items) = v else {
        panic!("{} is not an array", v.kind());
    };
    items
        .iter()
        .map(|x| u32::try_from(x.as_u64().expect("an id")).expect("an id fits u32"))
        .collect()
}

fn lists(v: &Json) -> Vec<Vec<u32>> {
    let Json::Array(items) = v else {
        panic!("{} is not an array", v.kind());
    };
    items.iter().map(ids).collect()
}

#[test]
#[ignore = "reads $BLOOMERY_DATA/nemotron-decision"]
fn the_reads_are_the_releases() {
    let (model, tokenizer) = open();
    let text = std::fs::read_to_string(data().join("reference.jsonl")).expect("the reference");
    let mut reads = 0;
    for line in text.lines() {
        let row = json::parse(line).expect("a reference row");
        let body = row.get("request").and_then(Json::as_str).expect("request");
        let req = model
            .request(&json::parse(body).expect("a request"))
            .expect("the release takes it");
        let asked = model.plan(&req).expect("a plan");
        let got = model.reads(&req, &asked, &tokenizer).expect("reads");
        let want = lists(row.get("reads").expect("reads"));
        assert_eq!(got, want, "{body}");
        let labels = lists(row.get("labels").expect("labels"));
        for (a, want) in asked.iter().zip(&labels) {
            assert_eq!(&model.label().labels().ids()[..a.outputs], want, "{body}");
        }
        reads += want.len();
    }
    assert!(reads >= 6, "{reads} reads");
}

#[test]
#[ignore = "reads $BLOOMERY_DATA/nemotron-decision"]
fn what_the_release_refuses_is_refused() {
    let (model, _) = open();
    let q = r#""questions":{"a":{"type":"noul","instructions":"x"}}"#;
    for (body, what) in [
        (format!(r#"{{{q}}}"#), "state is required"),
        (format!(r#"{{"state":"s","id":1,{q}}}"#), "unsupported field \"id\""),
        (format!(r#"{{"state":"s","assets":{{"i":1}},{q}}}"#), "assets"),
        (
            format!(r#"{{"state":"s","images":["data:image/png;base64,AA=="],{q}}}"#),
            "image input is not supported",
        ),
        (
            format!(
                r#"{{"state":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,AA=="}}}}]}}],{q}}}"#
            ),
            "image input is not supported",
        ),
        (r#"{"state":"s","questions":{}}"#.into(), "at least one question"),
        (r#"{"state":"s","questions":{"a":{"type":"noul"}}}"#.into(), "instructions"),
        (
            r#"{"state":"s","questions":{"a":{"type":"noul","instructions":"x","top":1}}}"#.into(),
            "unsupported field \"top\"",
        ),
        (
            r#"{"state":"s","questions":{"a":{"type":"noul","instructions":"x","criteria":{"yes":"y"}}}}"#
                .into(),
            "false and true",
        ),
        (
            r#"{"state":"s","questions":{"a":{"type":"choice","instructions":"x","criteria":{"one":1}}}}"#
                .into(),
            "at least two named choices",
        ),
        (
            r#"{"state":"s","questions":{"a":{"type":"score","instructions":"x","criteria":["one"]}}}"#
                .into(),
            "at least two levels",
        ),
    ] {
        let e = model
            .request(&json::parse(&body).expect("JSON"))
            .expect_err(&body)
            .to_string();
        assert!(e.contains(what), "{body}: {e}");
    }
    let many: Vec<String> = (0..257).map(|i| format!(r#""o{i}":null"#)).collect();
    let body = format!(
        r#"{{"state":"s","questions":{{"a":{{"type":"choice","instructions":"x","criteria":{{{}}}}}}}}}"#,
        many.join(",")
    );
    let req = model
        .request(&json::parse(&body).expect("JSON"))
        .expect("a request");
    let e = model.plan(&req).expect_err("257 options").to_string();
    assert!(e.contains("at most 256"), "{e}");
}

#[test]
#[ignore = "reads $BLOOMERY_DATA/nemotron-decision"]
fn an_answer_is_the_releases_formula() {
    let (model, _) = open();
    let body = r#"{"state":"s","questions":{
        "n":{"type":"noul","instructions":"x"},
        "s":{"type":"score","instructions":"x","criteria":["lo","mid","hi"]}}}"#;
    let req = model
        .request(&json::parse(body).expect("JSON"))
        .expect("a request");
    let asked = model.plan(&req).expect("a plan");
    // Scores ln 1 and ln 3 give 1/4 and 3/4; ln 1, ln 1 and ln 2 give 1/4, 1/4 and 1/2.
    let scores = vec![vec![0.0, 3f32.ln()], vec![0.0, 0.0, 2f32.ln()]];
    let a = model
        .label()
        .answers(&req, &asked, &scores)
        .expect("answers");
    let num = |q: &str, k: &str| {
        a.get(q)
            .and_then(|o| o.get(k))
            .and_then(Json::as_f64)
            .expect(k)
    };
    assert!(
        (num("n", "noul") - 0.75).abs() < 1e-6,
        "false is first, true second"
    );
    assert!((num("s", "score") - 1.25).abs() < 1e-6);
    // The mean distance to level 2 is 3/4; a uniform answer's to the middle level is 2/3.
    assert!(num("s", "confidence").abs() < 1e-9);
}
