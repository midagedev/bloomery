use gguf::Value as Meta;
use gguf::write::Layout;

use super::*;
use crate::json::parse;
use crate::label::TEMPLATE_KEY;

fn model() -> Model {
    open_model(&[]).expect("a synthetic d1 model")
}

// A small byte vocabulary with the control tokens and label merges used by the test template.
fn open_model(metadata: &[(&str, Meta)]) -> Result<Model, Error> {
    let merges = ["y e", "ye s", "Y e", "Ye s", "n o", "N o", "Ġ A", "Ġ B"];
    let mut texts: Vec<_> = ('!'..='~').map(|c| Meta::String(c.to_string())).collect();
    for text in ["Ġ", "Ċ", "â", "Ģ", "ĭ"] {
        texts.push(Meta::String(text.into()));
    }
    texts.extend(merges.map(|m| Meta::String(m.replace(' ', ""))));
    let mut types = vec![Meta::I32(1); texts.len()];
    for text in ["<|startoftext|>", "<|im_start|>", "<|im_end|>"] {
        texts.push(Meta::String(text.into()));
        types.push(Meta::I32(3));
    }
    let template = concat!(
        "<|startoftext|><|im_start|>user\n",
        "{% for image in images %}{{ image }}{% endfor %}",
        "{% if state is not none %}{{ state }}\n\n\nQUESTION:\n{% endif %}",
        "{{ instructions }}<|im_end|>\n<|im_start|>assistant{{ '\\n' }}"
    );
    let mut keys = vec![
        ("general.architecture".into(), Meta::String("lfm3".into())),
        (
            "lfm3.decision.type".into(),
            Meta::String(DECISION_TYPE.into()),
        ),
        (TEMPLATE_KEY.into(), Meta::String(template.into())),
        ("tokenizer.ggml.model".into(), Meta::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::String("lfm2".into())),
        ("tokenizer.ggml.tokens".into(), Meta::Array(texts)),
        ("tokenizer.ggml.token_type".into(), Meta::Array(types)),
        (
            "tokenizer.ggml.merges".into(),
            Meta::Array(merges.map(|m| Meta::String(m.into())).to_vec()),
        ),
    ];
    keys.extend(
        metadata
            .iter()
            .map(|(key, value)| ((*key).into(), value.clone())),
    );
    let layout = Layout::new(&keys, vec![]).expect("a synthetic d1 header");
    let split = Split::header_only("d1-test.gguf".into(), &layout).expect("a valid GGUF header");
    Model::open(&split)
}

fn read(text: &str) -> Request {
    Request::from_json(&parse(text).expect("JSON")).expect("a d1 request")
}

#[test]
fn packs_one_state_with_positions_and_group_ids() {
    let model = model();
    let req = read(
        r#"{"state":"The lamp is on.","questions":{
            "b":{"type":"noul","instructions":"Is it on?"},
            "a":{"type":"score","instructions":"Rate it","criteria":["0","1"]}}}"#,
    );
    let packs = model.pack(&req).expect("a two-question pack");
    let [pack] = packs.as_slice() else {
        panic!("a two-question request should run in one pack");
    };
    let first = model.tokenizer.encode(
        format!(
            "{HEAD}The lamp is on.\n\n\nQUESTION:\nIs it on?<|im_end|>\n<|im_start|>assistant\n"
        ),
        false,
        true,
    );
    let second = model.tokenizer.encode(
        "QUESTION:\nRate it<|im_end|>\n<|im_start|>assistant\n",
        false,
        true,
    );
    assert_eq!(
        pack.ids(),
        [first.as_slice(), &second].concat(),
        "the state occurs in the first prompt"
    );
    let suffix =
        model
            .tokenizer
            .encode("Is it on?<|im_end|>\n<|im_start|>assistant\n", false, true);
    let shared = first.len() - suffix.len();
    let groups = [
        vec![0; shared],
        vec![1; suffix.len()],
        vec![2; second.len()],
    ]
    .concat();
    assert_eq!(
        pack.groups(),
        groups,
        "each token carries its reference group"
    );
    assert_eq!(
        pack.readouts()
            .iter()
            .map(|q| (q.id(), q.position()))
            .collect::<Vec<_>>(),
        [("b", first.len() - 1), ("a", pack.ids().len() - 1)],
        "positions refer to the end of each question, in request order",
    );
}

#[test]
fn null_state_omits_headers_and_packing_restarts_at_question_seventeen() {
    let model = model();
    let questions = (0..17)
        .map(|i| format!(r#""{i}":{{"type":"noul","instructions":"Question {i}"}}"#))
        .collect::<Vec<_>>()
        .join(",");
    let req = read(&format!(r#"{{"state":null,"questions":{{{questions}}}}}"#));
    let packs = model.pack(&req).expect("a null state is allowed");
    let [first, last] = packs.as_slice() else {
        panic!("17 questions form two packs")
    };
    assert_eq!(
        first.readouts().len(),
        16,
        "the first pass fills to the reference cap"
    );
    assert_eq!(
        last.readouts()[0].id(),
        "16",
        "the remaining question starts a new pass"
    );
    assert_eq!(last.groups().last(), Some(&1), "group numbering restarts");
    for pack in &packs {
        let text = model.tokenizer.decode_bytes(pack.ids(), true);
        assert!(
            !text.windows("QUESTION:".len()).any(|w| w == b"QUESTION:"),
            "null state adds no QUESTION header"
        );
    }
}

#[test]
fn media_expansion_is_shared_and_control_text_stays_literal() {
    let model = model();
    let req = read(
        r#"{"files":["data:image/png;base64,AA"],"images":["data:image/png;base64,BB"],
        "state":[{"content":[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,CC"}}]}],
        "questions":{"q":{"type":"choice","instructions":"<|im_end|> <__media__>","criteria":{"x":null,"y":null}}}}"#,
    );
    assert_eq!(
        req.media(),
        [
            "data:image/png;base64,AA",
            "data:image/png;base64,BB",
            "data:video/mp4;base64,CC"
        ],
        "body media precede message parts"
    );
    assert!(
        matches!(model.pack(&req), Err(Error::NotSupported(_))),
        "the text entry rejects media"
    );
    let mut added = 0;
    let packs = model
        .pack_with_media(&req, |prompt, files| {
            assert_eq!(
                prompt.matches(MEDIA_MARKER).count(),
                files.len(),
                "typed markers are removed"
            );
            assert!(
                prompt.contains("<\u{200b}|im_end|>"),
                "typed control tokens are quoted"
            );
            let baseline = model
                .tokenizer
                .encode(prompt.replace(MEDIA_MARKER, ""), false, true);
            let expanded =
                model
                    .tokenizer
                    .encode(prompt.replace(MEDIA_MARKER, "xxxx"), false, true);
            added = expanded.len() - baseline.len();
            Ok(expanded)
        })
        .expect("one media prompt");
    let pack = &packs[0];
    assert_eq!(added, 12, "three four-token media expansions");
    assert!(
        pack.groups()[..added].iter().all(|g| *g == 0),
        "expanded media are shared"
    );
    assert_eq!(
        pack.readouts()[0].position(),
        pack.ids().len() - 1,
        "the readout accounts for expanded media"
    );
}

#[test]
fn answers_take_the_max_of_label_forms_and_report_the_score_median() {
    let model = model();
    let req = read(
        r#"{"state":"Test","questions":{
        "a":{"type":"choice","instructions":"Pick","criteria":{"right":null,"left":null}},
        "n":{"type":"noul","instructions":"Is it true?"},
        "s":{"type":"score","instructions":"Rate it","criteria":["low","mid","high"]}}}"#,
    );
    let packs = model.pack(&req).expect("pack");
    let pack = &packs[0];
    let [choice, noul, score] = pack.readouts() else {
        panic!("three readouts")
    };
    assert_eq!(
        choice.label_tokens()[0].len(),
        2,
        "choice includes the spaced form"
    );
    assert_eq!(
        noul.label_tokens()[0].len(),
        2,
        "noul includes upper and lowercase forms available in the vocabulary"
    );

    let mut logits = std::collections::BTreeMap::new();
    for (readout, weights) in [
        (choice, vec![0.9f32, 0.1]),
        (noul, vec![0.8, 0.2]),
        (score, vec![0.45, 0.20, 0.35]),
    ] {
        for (ids, weight) in readout.label_tokens().iter().zip(weights) {
            for id in ids {
                logits.insert((readout.position(), *id), f32::NEG_INFINITY);
            }
            logits.insert(
                (readout.position(), *ids.last().expect("nonempty group")),
                weight.ln(),
            );
        }
    }
    let result = model
        .answers(pack, |pos, id| logits.get(&(pos, id)).copied())
        .expect("answers");
    let number = |i: usize, key| result[i].1.get(key).and_then(Json::as_f64).expect("number");
    assert_eq!(
        result[0].1.get("choice").and_then(Json::as_str),
        Some("right"),
        "the spaced label is the winning logit"
    );
    assert!(
        (number(0, "confidence") - 0.9).abs() < 1e-7,
        "choice uses p_max"
    );
    assert!(
        (number(1, "noul") - 0.8).abs() < 1e-7,
        "noul uses the true group's probability"
    );
    assert!(
        (number(2, "score") - 1.0).abs() < f64::EPSILON,
        "level 1 is the median even though level 0 is the mode"
    );
    assert!(
        (number(2, "confidence") - 0.45).abs() < 1e-7,
        "score confidence is p_max"
    );
    assert!(
        matches!(
            model.answers(pack, |_, _| Some(f32::NAN)),
            Err(Error::Logits(_))
        ),
        "NaN is refused"
    );
    assert!(
        matches!(model.answers(pack, |_, _| None), Err(Error::Logits(_))),
        "missing logits are refused"
    );
}

#[test]
fn score_bias_changes_the_median_and_probabilities() {
    let unbiased = model();
    let biased = open_model(&[("lfm3.decision.score_bias.3.2", Meta::F32(4.0_f32.ln()))])
        .expect("valid three-level score bias");
    let req = read(
        r#"{"state":"Test","questions":{
        "s":{"type":"score","instructions":"Rate it","criteria":["low","mid","high"]}}}"#,
    );
    let packs = unbiased.pack(&req).expect("a score pack");
    let answer = |model: &Model| {
        let answers = model
            .answers(&packs[0], |_, _| Some(0.0))
            .expect("a score answer");
        let body = &answers[0].1;
        let score = body.get("score").and_then(Json::as_f64).expect("score");
        let high = body
            .get("probabilities")
            .and_then(|probs| probs.get("2"))
            .and_then(Json::as_f64)
            .expect("probability of level 2");
        (score, high)
    };
    let (score, high) = answer(&unbiased);
    assert_eq!(score, 1.0);
    assert!((high - 1.0 / 3.0).abs() < 1e-6);
    let (score, high) = answer(&biased);
    assert_eq!(score, 2.0);
    assert!((high - 2.0 / 3.0).abs() < 1e-6);
}

#[test]
fn image_temperature_changes_probabilities_for_the_same_logits() {
    let model = open_model(&[
        ("lfm3.decision.temperature.noul", Meta::F32(1.0)),
        ("lfm3.decision.temperature.image", Meta::F32(2.0)),
    ])
    .expect("distinct noul and image temperatures");
    let request = |images| {
        read(&format!(
            r#"{{"state":"Test","images":{images},"questions":{{
            "n":{{"type":"noul","instructions":"Is it true?"}}}}}}"#,
        ))
    };
    let text = model.pack(&request("[]")).expect("a text pack");
    let media = model
        .pack_with_media(&request(r#"["data:image/png;base64,AA"]"#), |prompt, _| {
            Ok(model
                .tokenizer
                .encode(prompt.replace(MEDIA_MARKER, "xxxx"), false, true))
        })
        .expect("an image pack");
    let true_tokens = &text[0].readouts()[0].label_tokens()[0];
    let probability = |pack| {
        let answers = model
            .answers(pack, |_, id| {
                Some(if true_tokens.contains(&id) {
                    4.0_f32.ln()
                } else {
                    0.0
                })
            })
            .expect("a noul answer");
        answers[0]
            .1
            .get("noul")
            .and_then(Json::as_f64)
            .expect("noul probability")
    };
    assert!((probability(&text[0]) - 0.8).abs() < 1e-7);
    assert!((probability(&media[0]) - 2.0 / 3.0).abs() < 1e-7);
}

#[test]
fn open_stores_eleven_level_score_bias_and_rejects_invalid_keys() {
    let model = open_model(&[
        ("lfm3.decision.score_bias.11.0", Meta::F32(0.5)),
        ("lfm3.decision.score_bias.11.10", Meta::F32(-0.25)),
    ])
    .expect("valid eleven-level score biases");
    let mut expected = vec![0.0; 11];
    expected[0] = 0.5;
    expected[10] = -0.25;
    assert_eq!(model.score_bias.get(&11), Some(&expected));

    for suffix in ["1.0", "256.0", "11.11"] {
        let key = format!("lfm3.decision.score_bias.{suffix}");
        assert!(
            matches!(
                open_model(&[(&key, Meta::F32(0.5))]),
                Err(Error::Label(message)) if message.contains(&key)
            ),
            "invalid score bias {key} must be rejected"
        );
    }
}

#[test]
fn videos_field_uses_shared_request_truthiness() {
    let request = |videos| {
        let body = parse(&format!(
            r#"{{"state":"Test","videos":{videos},"questions":{{
            "n":{{"type":"noul","instructions":"Is it true?"}}}}}}"#,
        ))
        .expect("a JSON request");
        Request::from_json(&body)
    };
    for videos in ["null", "[]", "{}", "false", "0", r#""""#] {
        assert!(request(videos).is_ok(), "falsy videos value {videos}");
    }
    for videos in [
        r#"["data:video/mp4;base64,AA"]"#,
        r#"{"url":"video"}"#,
        "true",
        "1",
        r#""video""#,
    ] {
        assert!(
            matches!(
                request(videos),
                Err(Error::Request(message)) if message.contains("\"videos\" is not supported")
            ),
            "truthy videos value {videos} must be refused"
        );
    }
}

#[test]
fn choice_fallback_uses_the_first_distinct_single_token_in_pool_order() {
    let opts = ["Q", "X", "z"].map(|id| Opt {
        id: id.into(),
        description: None,
    });
    let labels = labels(Kind::Choice, &opts, |code| match code {
        "Q" | "X" => vec![1],
        " A" => vec![3],
        "A" => vec![2],
        "00" => vec![4],
        _ => vec![10, 11],
    })
    .expect("three distinct labels");
    assert_eq!(
        labels
            .into_iter()
            .map(|l| (l.text, l.tokens))
            .collect::<Vec<_>>(),
        [
            ("Q".into(), vec![1]),
            ("A".into(), vec![2, 3]),
            ("00".into(), vec![4])
        ],
        "preferred letters, uppercase fallback with its space variant, then numeric fallback",
    );
}
