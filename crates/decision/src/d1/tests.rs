use gguf::Value as Meta;

use super::*;
use crate::json::parse;

// A small byte vocabulary with the control tokens and label merges used by the test template.
fn model() -> Model {
    let merges = ["y e", "ye s", "Y e", "Ye s", "n o", "N o", "Ġ A", "Ġ B"];
    let mut texts: Vec<_> = ('!'..='~').map(|c| Meta::String(c.to_string())).collect();
    for text in ["Ġ", "Ċ", "â", "Ģ", "ĭ"] {
        texts.push(Meta::String(text.into()));
    }
    texts.extend(merges.map(|m| Meta::String(m.replace(' ', ""))));
    let mut types = vec![Meta::I32(1); texts.len()];
    let control = ["<|startoftext|>", "<|im_start|>", "<|im_end|>"].map(|text| {
        let id = u32::try_from(texts.len()).expect("small vocabulary");
        texts.push(Meta::String(text.into()));
        types.push(Meta::I32(3));
        id
    });
    let tokenizer = Tokenizer::from_keys(&[
        ("tokenizer.ggml.model".into(), Meta::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::String("lfm2".into())),
        ("tokenizer.ggml.tokens".into(), Meta::Array(texts)),
        ("tokenizer.ggml.token_type".into(), Meta::Array(types)),
        (
            "tokenizer.ggml.merges".into(),
            Meta::Array(merges.map(|m| Meta::String(m.into())).to_vec()),
        ),
    ])
    .expect("a synthetic d1 vocabulary");
    let template = ChatTemplate::parse(concat!(
        "<|startoftext|><|im_start|>user\n",
        "{% for image in images %}{{ image }}{% endfor %}",
        "{% if state is not none %}{{ state }}\n\n\nQUESTION:\n{% endif %}",
        "{{ instructions }}<|im_end|>\n<|im_start|>assistant{{ '\\n' }}"
    ))
    .expect("a template with the d1 prefix and state boundary");
    Model {
        tokenizer,
        template,
        temperatures: Temperatures::default(),
        score_bias: std::array::from_fn(|_| Vec::new()),
        control: control.to_vec(),
    }
}

fn read(text: &str) -> Request {
    Request::from_json(&parse(text).expect("JSON")).expect("a d1 request")
}

#[test]
fn packs_one_state_with_positions_and_the_full_attention_group_mask() {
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

    let mask = [[true, true, true], [true, true, false], [true, false, true]];
    for (query, row) in mask.into_iter().enumerate() {
        for (key, expected) in row.into_iter().enumerate() {
            assert_eq!(
                full_attention_allows(
                    pack.groups()[[0, shared, first.len()][query]],
                    pack.groups()[[0, shared, first.len()][key]]
                ),
                expected,
                "query {query}, key {key}"
            );
        }
    }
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
