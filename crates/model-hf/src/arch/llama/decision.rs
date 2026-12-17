//! What NVIDIA's Nemotron 3.5 Decision (`ministral3`, class `NemotronForDecision`) adds to the
//! dense trunk: its config keys, its YaRN rope and the scale of its queries, and the decision keys
//! the folder holds beside the config (`decision.json`, `decision_template.jinja`), in the names
//! llama.cpp's converter writes a `mistral3` file with.

use std::path::Path;

use gguf::Value;
use hf::schema::{Fields, Rule::*, Type};

use super::Section;
use crate::folder::{Error, read_json};

/// `decision.type` of the file ([`header`]); the readers of the model take no other.
const DECISION_TYPE: &str = "nvidia-nemotron-decision";

/// The header's context key, which the decision's own limit sets.
const CONTEXT: &str = "context_length";

/// The family's `config.json` keys, the first table checked.
pub(super) const FIELDS: &Fields = &[
    ("architectures", Need(r#"[["NemotronForDecision"]]"#)),
    ("model_type", Need(r#"["ministral3"]"#)),
    ("is_causal", Need("[false]")),
    ("mlp_bias", Only("[false]")),
    ("sliding_window", Only("[null]")),
    ("rope_parameters", Read),
    ("rope_theta", Only("[null]")),
    ("rope_scaling", Only("[null]")),
    // Each held against decision.json's.
    ("mask_token_id", Read),
    ("state_end_token_id", Read),
    (
        "model_max_length",
        Ignore(
            Type::Number,
            "a read's limit is decision.json's max_input_tokens",
        ),
    ),
];

/// `rope_parameters`: YaRN at net magnitude 1, and the queries' scale.
const ROPE: &Fields = &[
    ("rope_type", Need(r#"["yarn"]"#)),
    ("rope_theta", Read),
    ("factor", Read),
    ("original_max_position_embeddings", Read),
    ("beta_fast", Read),
    ("beta_slow", Read),
    ("mscale", Need("[1.0]")),
    ("mscale_all_dim", Need("[1.0]")),
    ("llama_4_scaling_beta", Read),
];

/// `decision.json`'s keys.
const DECISION: &Fields = &[
    ("labels", Read),
    ("temperature", Read),
    ("state_end_token_id", Read),
    ("readout_token_id", Read),
    ("max_input_tokens", Read),
    ("noul_options", Need(r#"[["false", "true"]]"#)),
    // The prompt layouts agree on the weights; the default is the one the template spells.
    (
        "decision_attention_layout",
        Need(r#"["state_sees_own_question"]"#),
    ),
    ("max_questions", Need("[512]")),
    (
        "max_candidates_per_read",
        Ignore(
            Type::Number,
            "bounds a read of several questions; a read here holds one",
        ),
    ),
];

/// The question types a decision is asked as.
const TYPES: [&str; 3] = ["choice", "score", "noul"];

/// The rope's base and the header keys `rope_parameters` makes.
pub(super) fn rope(root: &Section<'_, Error>) -> Result<(f32, Vec<(String, Value)>), Error> {
    let c = Section::<Error>::new(
        root.field("rope_parameters")?,
        "config.json.rope_parameters",
    )?;
    c.check(&[ROPE])?;
    let number = |key: &str| c.number(key).map(Value::F32);
    let keys = [
        ("rope.scaling.type", Value::String("yarn".into())),
        ("rope.scaling.factor", number("factor")?),
        (
            "rope.scaling.original_context_length",
            Value::U32(c.count("original_max_position_embeddings")?),
        ),
        ("rope.scaling.yarn_beta_fast", number("beta_fast")?),
        ("rope.scaling.yarn_beta_slow", number("beta_slow")?),
        (
            "rope.scaling.yarn_log_multiplier",
            number("mscale_all_dim")?,
        ),
        (
            "attention.temperature_scale",
            number("llama_4_scaling_beta")?,
        ),
        ("attention.causal", Value::Bool(false)),
    ];
    Ok((
        c.number("rope_theta")?,
        keys.map(|(k, v)| (k.to_string(), v)).to_vec(),
    ))
}

/// The two ids the config and `decision.json` both hold: the readout's and the state end's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ids {
    readout: u32,
    state_end: u32,
}

impl Ids {
    pub(super) fn of(root: &Section<'_, Error>) -> Result<Ids, Error> {
        Ok(Ids {
            readout: root.count("mask_token_id")?,
            state_end: root.count("state_end_token_id")?,
        })
    }
}

/// `keys`, the trunk's under `arch`, with the decision's of the folder `dir`: the read's limit as
/// the context, the labels, the temperatures, the two token ids and the prompt's template.
pub(super) fn header(
    dir: &Path,
    arch: &str,
    ids: Ids,
    mut keys: Vec<(String, Value)>,
) -> Result<Vec<(String, Value)>, Error> {
    let json = read_json(&dir.join("decision.json"))?;
    let c = Section::<Error>::new(&json, "decision.json")?;
    c.check(&[DECISION])?;
    let held = Ids {
        readout: c.count("readout_token_id")?,
        state_end: c.count("state_end_token_id")?,
    };
    if held != ids {
        return Err(Error::Refused(format!(
            "decision.json names {held:?}, where config.json names {ids:?}"
        )));
    }
    let labels = labels(&c)?;
    let context = format!("{arch}.{CONTEXT}");
    let limit = c.count("max_input_tokens")?;
    match keys.iter_mut().find(|(key, _)| *key == context) {
        Some((_, value)) => *value = Value::U32(limit),
        None => keys.push((context, Value::U32(limit))),
    }
    let temperature = Section::<Error>::new(c.field("temperature")?, "decision.json.temperature")?;
    temperature.check(&[&TYPES.map(|t| (t, Read))])?;
    let decision = |key: &str| format!("{arch}.decision.{key}");
    for t in TYPES {
        let value = Value::F32(temperature.number(t)?);
        keys.push((decision(&format!("temperature.{t}")), value));
    }
    let path = dir.join("decision_template.jinja");
    let template = std::fs::read_to_string(&path)
        .map_err(|e| Error::Refused(format!("{}: {e}", path.display())))?;
    keys.extend([
        (decision("type"), Value::String(DECISION_TYPE.into())),
        (decision("labels"), Value::Array(labels)),
        (decision("state_end_token_id"), Value::U32(ids.state_end)),
        (
            "tokenizer.ggml.mask_token_id".to_string(),
            Value::U32(ids.readout),
        ),
        (
            "tokenizer.chat_template.systemone".to_string(),
            Value::String(template),
        ),
    ]);
    Ok(keys)
}

/// The labels, one list for every question type: a file holds one, so a type whose codes are not
/// the first of the choice's is refused.
fn labels(c: &Section<'_, Error>) -> Result<Vec<Value>, Error> {
    let by_type = Section::<Error>::new(c.field("labels")?, "decision.json.labels")?;
    by_type.check(&[&TYPES.map(|t| (t, Read))])?;
    let all = by_type.array(TYPES[0])?;
    for t in TYPES {
        if !all.starts_with(by_type.array(t)?) {
            return Err(by_type.bad(t, "are not the first of the choice's codes"));
        }
    }
    all.iter()
        .map(|label| label.as_str().map(|s| Value::String(s.into())))
        .collect::<Option<Vec<_>>>()
        .filter(|l| !l.is_empty())
        .ok_or_else(|| by_type.bad(TYPES[0], "must be a list of codes"))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value as Json, json};

    use super::*;

    /// The release's keys at their values, with three labels.
    fn decision() -> Json {
        json!({
            "labels": {"choice": ["A", "B", "C"], "score": ["A", "B", "C"], "noul": ["A", "B"]},
            "temperature": {"choice": 1.0, "score": 0.5, "noul": 1.0},
            "noul_options": ["false", "true"],
            "max_candidates_per_read": 1024,
            "max_questions": 512,
            "max_input_tokens": 131072,
            "state_end_token_id": 101,
            "readout_token_id": 100,
            "decision_attention_layout": "state_sees_own_question"
        })
    }

    fn header_of(tag: &str, json: &Json) -> Result<Vec<(String, Value)>, String> {
        let dir = crate::test_support::temp_dir(tag);
        std::fs::write(dir.join("decision.json"), json.to_string()).unwrap();
        std::fs::write(
            dir.join("decision_template.jinja"),
            "{{ decision_content }}",
        )
        .unwrap();
        let ids = Ids {
            readout: 100,
            state_end: 101,
        };
        let trunk = vec![("a.context_length".to_string(), Value::U32(262_144))];
        let got = header(&dir, "a", ids, trunk).map_err(|e| e.to_string());
        std::fs::remove_dir_all(&dir).unwrap();
        got
    }

    /// The context is the decision's limit, once, and every key the request side reads is there.
    #[test]
    fn the_folder_s_decision_is_the_files() {
        let keys = header_of("decision-header", &decision()).expect("the folder's keys");
        let of = |key: &str| {
            let mut all = keys.iter().filter(|(k, _)| k == key).map(|(_, v)| v);
            let one = all.next().cloned();
            assert!(all.next().is_none(), "{key} twice");
            one
        };
        assert_eq!(of("a.context_length"), Some(Value::U32(131_072)));
        assert_eq!(of("a.decision.temperature.score"), Some(Value::F32(0.5)));
        assert_eq!(of("a.decision.state_end_token_id"), Some(Value::U32(101)));
        assert_eq!(of("tokenizer.ggml.mask_token_id"), Some(Value::U32(100)));
        let labels = ["A", "B", "C"].map(|l| Value::String(l.into()));
        assert_eq!(of("a.decision.labels"), Some(Value::Array(labels.to_vec())));
        assert!(of("tokenizer.chat_template.systemone").is_some());
    }

    /// A folder whose two files disagree, whose types do not share their codes, or that holds a
    /// key no reader honors is refused by that key.
    #[test]
    fn a_decision_the_readout_does_not_run_is_refused() {
        for (tag, key, value) in [
            ("readout", "readout_token_id", json!(99)),
            (
                "labels",
                "labels",
                json!({"choice": ["A"], "score": ["B"], "noul": ["A"]}),
            ),
            ("layout", "decision_attention_layout", json!("packed")),
            ("unknown", "extra", json!(1)),
        ] {
            let mut json = decision();
            json[key] = value;
            let why = header_of(&format!("decision-{tag}"), &json).expect_err(tag);
            assert!(why.contains("decision.json"), "{tag}: {why}");
        }
    }
}
