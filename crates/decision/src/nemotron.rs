//! Nemotron 3.5 Decision's host side, in the release's accuracy layout
//! (`state_sees_own_question`, the checkpoint's default): one read a question, the state and the
//! question in one prompt whose positions all attend to each other, and the answer the
//! language-model head's logits at the label tokens, taken at the prompt's last token.
//!
//! The rules are the release's `decision_utils.py` (`prepare_decisions`, `_questions`) at
//! `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcf`, and llama.cpp b13263's
//! (`fill_task_nemotron`), which reads them from the same GGUF keys. A prompt is the `systemone`
//! template's state part over `{"state": ...` (the JSON object left open), the state-end token, and
//! its question part over `, "question": ..., "options": [...]}`, which ends at the readout token.

use gguf::Split;
use jinja::{ChatTemplate, Floats};
use serde_json::{Map, Value};
use tokenizer::{Tokenizer, attr};

use crate::Error;
use crate::json::Json;
use crate::label::{Asked, LabelModel, Labels, Policy, Temperatures, read_template};
use crate::release::nemotron::{BACKBONES, DECISION_TYPE, MAX_QUESTIONS};
use crate::render::dumps_spaced;
use crate::request::{
    Kind, Opt, Question, Request, Rules, parse_questions, request_state, take_images,
};
use crate::rows::output_rows;

const NOUL_FALSE: &str = "No, the condition does not hold.";
const NOUL_TRUE: &str = "Yes, the condition holds.";

/// The release's private marking characters, which it takes out of a request's text. The first
/// stands for the content in a rendered template.
const MARKS: [char; 2] = ['\u{F0000}', '\u{F0001}'];

const POLICY: Policy = Policy {
    rules: Rules {
        choice_sorted: false,
        noul_true_first: false,
        noul_defaults: false,
        strict: false,
    },
    noul_ratings: None,
    choice_variants: 1,
    sort_keys: false,
    bucket: |_| "all",
};

/// The model of one file: its template, labels, head rows and the two tokens a prompt is built on.
pub struct Model {
    label: LabelModel,
    template: ChatTemplate,
    /// The token after the state (`decision.state_end_token_id`).
    state_end: u32,
    /// The token the answer is read at (`tokenizer.ggml.mask_token_id`).
    readout: u32,
    /// The most tokens one read holds (`context_length`).
    max_input: usize,
}

impl Model {
    /// The model `split` holds. Each label must be one token of its own, the state-end and readout
    /// tokens two different ids, and attention not causal: each is refused by name otherwise.
    pub fn open(split: &Split, tokenizer: &Tokenizer) -> Result<Model, Error> {
        let bad = |what: String| Error::Label(format!("{DECISION_TYPE}: {what}"));
        if !split.architecture().is_some_and(|a| BACKBONES.contains(&a))
            || split.arch_get_str("decision.type") != Some(DECISION_TYPE)
        {
            return Err(bad(format!(
                "expected {}.decision.type = {DECISION_TYPE}",
                BACKBONES[0]
            )));
        }
        if split
            .value(&split.arch_key("attention.causal"))
            .and_then(gguf::Value::as_bool)
            != Some(false)
        {
            return Err(bad(
                "attention.causal is not false; the model reads both ways".into(),
            ));
        }
        let texts = split
            .value(&split.arch_key("decision.labels"))
            .and_then(|v| match v {
                gguf::Value::Array(items) => Some(items),
                _ => None,
            })
            .ok_or_else(|| bad("the file has no decision.labels".into()))?
            .iter()
            .map(|v| v.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("decision.labels holds a value that is not text".into()))?;
        let labels = Labels::from_texts(texts, |t| tokenizer.encode(t, false, false))?;
        let token = |key: &str, value: Option<&gguf::Value>| {
            value
                .and_then(gguf::Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
                .filter(|&id| (id as usize) < tokenizer.n_vocab())
                .ok_or_else(|| bad(format!("{key} names no token of the vocabulary")))
        };
        let state_end = token(
            "decision.state_end_token_id",
            split.value(&split.arch_key("decision.state_end_token_id")),
        )?;
        let readout = token(
            "tokenizer.ggml.mask_token_id",
            split.value("tokenizer.ggml.mask_token_id"),
        )?;
        if state_end == readout {
            return Err(bad(format!(
                "the state-end token and the readout token are both {readout}"
            )));
        }
        let size = |key: &str| {
            split
                .arch_get_u64(key)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| bad(format!("the file has no {key}")))
        };
        let rows = output_rows(split, labels.ids())?;
        let label = LabelModel::new(
            POLICY,
            read_template(split)?,
            labels,
            rows,
            size("embedding_length")?,
            Temperatures::from_split(split)?,
        )?;
        Ok(Model {
            label,
            template: read_template(split)?,
            state_end,
            readout,
            max_input: size("context_length")?,
        })
    }

    /// The labels' head rows, the scores of a hidden state and the answers of scores, shared with
    /// the other label readouts.
    #[must_use]
    pub fn label(&self) -> &LabelModel {
        &self.label
    }

    /// A request validated by the release's rules: no field it does not read, 1 to
    /// [`MAX_QUESTIONS`] named questions, each with `instructions` (null is a value here).
    pub fn request(&self, body: &Json) -> Result<Request, Error> {
        let state = request_state(body)?.clone();
        let Json::Object(fields) = body else {
            unreachable!("request_state admits only an object");
        };
        for (key, value) in fields {
            match (key.as_str(), value) {
                ("state" | "questions" | "model" | "images", _) => {}
                ("assets", Json::Object(o)) if o.is_empty() => {}
                ("assets", _) => {
                    return Err(Error::Request(
                        "assets must be an empty object: this model decides on text".into(),
                    ));
                }
                _ => {
                    return Err(Error::Request(format!(
                        "unsupported field {key:?}: this model reads state and questions"
                    )));
                }
            }
        }
        if !take_images(body, &state)?.0.is_empty() {
            return Err(Error::NotSupported(
                "image input is not supported by this model: it decides on text".into(),
            ));
        }
        if let Some(Json::Object(questions)) = body.get("questions") {
            if questions.len() > MAX_QUESTIONS {
                return Err(Error::Request(format!(
                    "{} questions, this model answers at most {MAX_QUESTIONS} a request",
                    questions.len()
                )));
            }
            for (id, q) in questions {
                check_question(id, q).map_err(|what| Error::Question {
                    id: id.clone(),
                    what,
                })?;
            }
        }
        Ok(Request {
            state,
            questions: parse_questions(body, &POLICY.rules)?,
            images: Vec::new(),
        })
    }

    /// Every question of `req` with its options, described as the prompt describes them.
    pub fn plan(&self, req: &Request) -> Result<Vec<Asked>, Error> {
        let mut asked = self.label.plan(req)?;
        for a in &mut asked {
            describe(&req.questions[a.question], &mut a.options);
        }
        Ok(asked)
    }

    /// One read a question, in the request's order: the state's tokens, the state-end token, the
    /// question's tokens up to the readout token. A read past the model's limit is refused, never
    /// cut.
    pub fn reads(
        &self,
        req: &Request,
        asked: &[Asked],
        tokenizer: &Tokenizer,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let text = |s: &str| Json::Str(s.to_owned());
        let object = |pairs: Vec<(&str, Json)>| {
            Json::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        };
        let state = dumps_spaced(&object(vec![("state", req.state.clone())]));
        let open = state.strip_suffix('}').expect("a JSON object ends in }");
        let mut head = self.part("state", open, tokenizer)?;
        if head
            .iter()
            .any(|&id| id == self.state_end || id == self.readout)
        {
            return Err(Error::Label(
                "the rendered state holds the state-end or the readout token".into(),
            ));
        }
        head.push(self.state_end);
        let mut reads = Vec::with_capacity(asked.len());
        for a in asked {
            let q = &req.questions[a.question];
            let options = a
                .options
                .iter()
                .enumerate()
                .map(|(i, o)| {
                    object(vec![
                        ("code", text(self.label.labels().text(i))),
                        ("label", text(&o.id)),
                        ("meaning", o.description.clone().unwrap_or(Json::Null)),
                    ])
                })
                .collect();
            let question = dumps_spaced(&object(vec![
                ("question", q.instructions.clone().unwrap_or(Json::Null)),
                ("options", Json::Array(options)),
            ]));
            let rest = question.strip_prefix('{').expect("a JSON object opens {");
            let tail = self.part("question", &format!(", {rest}"), tokenizer)?;
            let marks = tail.iter().filter(|&&id| id == self.readout).count();
            if tail.last() != Some(&self.readout) || marks != 1 || tail.contains(&self.state_end) {
                return Err(Error::Question {
                    id: q.id.clone(),
                    what: "the rendered prompt does not end in its one readout token".into(),
                });
            }
            let n = head.len() + tail.len();
            if n > self.max_input {
                return Err(Error::Question {
                    id: q.id.clone(),
                    what: format!(
                        "{n} tokens, past the model's {} a read; the input is not truncated",
                        self.max_input
                    ),
                });
            }
            reads.push([head.as_slice(), &tail].concat());
        }
        Ok(reads)
    }

    /// The ids of the template's part `part` over `content`. The template's own text and the
    /// content are tokenized apart, and a spelling of a control token in the content is the ids of
    /// its text, cut from the text on both sides of it.
    fn part(&self, part: &str, content: &str, tokenizer: &Tokenizer) -> Result<Vec<u32>, Error> {
        let bad =
            |what: String| Error::Label(format!("the systemone template, {part} part: {what}"));
        let mut input = Map::new();
        input.insert("decision_content".into(), Value::String(MARKS[0].into()));
        input.insert("decision_part".into(), Value::String(part.into()));
        let text = self
            .template
            .render_with(&input, Floats::Cpp)
            .map_err(|e| bad(e.to_string()))?;
        let (before, after) = text
            .split_once(MARKS[0])
            .filter(|(_, after)| !after.contains(MARKS[0]))
            .ok_or_else(|| bad("it does not write the content once".into()))?;
        let mut ids = tokenizer.encode(before, false, true);
        for id in tokenizer.encode(content.replace(MARKS, ""), false, true) {
            let reserved = tokenizer
                .attr(id)
                .is_some_and(|a| a & (attr::CONTROL | attr::UNKNOWN) != 0);
            match tokenizer.text(id).filter(|_| reserved) {
                Some(spelling) => ids.extend(tokenizer.encode(spelling, false, false)),
                None => ids.push(id),
            }
        }
        ids.extend(tokenizer.encode(after, false, true));
        Ok(ids)
    }
}

/// The release's checks of one question that the shared ones do not make.
fn check_question(id: &str, q: &Json) -> Result<(), String> {
    let Json::Object(fields) = q else {
        return Err(format!("the question is {}, not an object", q.kind()));
    };
    if id.is_empty() || q.get("instructions").is_none() {
        return Err("a question needs a name and instructions".into());
    }
    if let Some((key, _)) = fields
        .iter()
        .find(|(k, _)| !matches!(k.as_str(), "type" | "instructions" | "criteria"))
    {
        return Err(format!("unsupported field {key:?}"));
    }
    match (q.get("type").and_then(Json::as_str), q.get("criteria")) {
        (Some("noul"), None | Some(Json::Null)) => Ok(()),
        (Some("noul"), Some(Json::Object(c)))
            if c.iter().all(|(k, _)| k == "false" || k == "true") =>
        {
            Ok(())
        }
        (Some("noul"), _) => Err("criteria may only describe false and true".into()),
        (Some("choice"), Some(Json::Object(c)))
            if c.len() < 2 || c.iter().any(|(k, _)| k.is_empty()) =>
        {
            Err("criteria must hold at least two named choices".into())
        }
        (Some("score"), Some(Json::Array(c))) if c.len() < 2 => {
            Err("criteria must hold at least two levels".into())
        }
        _ => Ok(()),
    }
}

/// A noul side the criteria do not name has the release's sentence; one they give as null has none.
fn describe(q: &Question, options: &mut [Opt]) {
    if q.kind != Kind::Noul {
        return;
    }
    for o in options {
        if q.criteria.as_ref().and_then(|c| c.get(&o.id)).is_none() {
            let sentence = if o.id == "true" {
                NOUL_TRUE
            } else {
                NOUL_FALSE
            };
            o.description = Some(Json::Str(sentence.to_owned()));
        }
    }
}
