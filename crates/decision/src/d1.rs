//! d1-2B's host-side SystemOne path, pinned to llama.cpp
//! [b12774 (171527522)](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44).
//! The prompt and label rules are in `tools/server/server-decision.cpp` and the full-attention
//! group mask is in `src/llama-graph.cpp` (`llm_graph_input_attn_no_cache::set_input`).

mod labels;
mod request;

use gguf::Split;
use jinja::{ChatTemplate, Floats};
use serde_json::Value;
use tokenizer::{Tokenizer, attr};

use self::labels::{Label, labels, max_logit};
pub use self::request::Request;
use crate::Error;
use crate::answer::softmax_shifted;
use crate::encode::NO_IMAGE_INPUT;
use crate::json::Json;
use crate::label::{Readout, Temperatures, format_answer, read_template, template_input};
use crate::release::d1::{BACKBONES, DECISION_TYPE, RULES};
use crate::request::{Kind, Opt, Question};

const HEAD: &str = "<|startoftext|><|im_start|>user\n";
const QUESTION_HEADER: &str = "QUESTION:\n";
const MEDIA_MARKER: &str = "<__media__>";
const ZWSP: char = '\u{200b}';

/// Questions per forward pass (llama.cpp's `COMMON_DECISION_LFM3_D1_SET_SIZE`).
pub const MAX_QUESTIONS_PER_PACK: usize = 16;

/// A question's readout position and the label-token groups of its options.
#[derive(Debug)]
pub struct QuestionReadout {
    id: String,
    kind: Kind,
    options: Vec<Opt>,
    position: usize,
    label_tokens: Vec<Vec<u32>>,
}

impl QuestionReadout {
    /// The question's key in the SystemOne request.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The zero-based token position whose logits answer the question.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// One group of token IDs per option, in the question's option order.
    #[must_use]
    pub fn label_tokens(&self) -> &[Vec<u32>] {
        &self.label_tokens
    }
}

/// One forward pass. The state is shared and each question selects its own output position.
#[derive(Debug)]
pub struct Pack {
    ids: Vec<u32>,
    groups: Vec<u8>,
    readouts: Vec<QuestionReadout>,
    has_media: bool,
}

impl Pack {
    /// The packed prompt's token IDs in forward-pass order.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// One full-attention group ID per token. Group 0 is shared, groups 1 to 16 are questions.
    #[must_use]
    pub fn groups(&self) -> &[u8] {
        &self.groups
    }

    /// Question readouts in request order.
    #[must_use]
    pub fn readouts(&self) -> &[QuestionReadout] {
        &self.readouts
    }
}

/// Whether two token groups can attend to one another in a full-attention layer.
/// The sliding layers retain their separate causal window mask.
#[must_use]
pub fn full_attention_allows(query_group: u8, key_group: u8) -> bool {
    query_group == 0 || key_group == 0 || key_group == query_group
}

/// The d1 GGUF's vocabulary, prompt template, and output calibration.
pub struct Model {
    tokenizer: Tokenizer,
    template: ChatTemplate,
    temperatures: Temperatures,
    score_bias: [Vec<f64>; 11],
    control: Vec<u32>,
}

impl Model {
    /// Read a d1 GGUF's SystemOne template, tokenizer and calibration from its header.
    pub fn open(split: &Split) -> Result<Self, Error> {
        if !split
            .architecture()
            .is_some_and(|arch| BACKBONES.contains(&arch))
            || split.arch_get_str("decision.type") != Some(DECISION_TYPE)
        {
            return Err(Error::Label(format!(
                "expected lfm3.decision.type = {DECISION_TYPE}"
            )));
        }
        let tokenizer = Tokenizer::from_keys(split.keys())
            .map_err(|e| Error::Label(format!("d1 tokenizer: {e}")))?;
        let mut control = Vec::new();
        for &id in tokenizer.special_tokens() {
            if tokenizer.attr(id).is_some_and(|a| a & attr::CONTROL != 0)
                && let Some(text) = tokenizer.text(id).filter(|text| text.len() >= 2)
            {
                if text.chars().nth(1).is_none() || text.contains(ZWSP) {
                    return Err(Error::Label(format!(
                        "d1 cannot quote control token {text:?}"
                    )));
                }
                control.push(id);
            }
        }
        control.sort_by_key(|&id| {
            (
                std::cmp::Reverse(tokenizer.text(id).map_or(0, str::len)),
                id,
            )
        });
        Ok(Self {
            tokenizer,
            template: read_template(split)?,
            temperatures: Temperatures::from_split(split)?,
            score_bias: read_score_bias(split)?,
            control,
        })
    }

    /// Tokenize a text request into packs of up to 16 questions with one state per pack.
    pub fn pack(&self, req: &Request) -> Result<Vec<Pack>, Error> {
        if !req.media.is_empty() {
            return Err(Error::NotSupported(NO_IMAGE_INPUT.into()));
        }
        self.pack_with_media(req, |text, _| Ok(self.tokenizer.encode(text, false, true)))
    }

    /// Pack a request via a media tokenizer for the first full prompt of each pack. The callback
    /// replaces each `<__media__>` marker with its token positions in media order. Those positions
    /// are in the shared group and count toward every readout position in that pack.
    pub fn pack_with_media(
        &self,
        req: &Request,
        mut first_tokens: impl FnMut(&str, &[String]) -> Result<Vec<u32>, Error>,
    ) -> Result<Vec<Pack>, Error> {
        let head = format!("{HEAD}{}", MEDIA_MARKER.repeat(req.media.len()));
        req.questions
            .chunks(MAX_QUESTIONS_PER_PACK)
            .map(|questions| self.pack_set(req, questions, &head, &mut first_tokens))
            .collect()
    }

    fn pack_set(
        &self,
        req: &Request,
        questions: &[Question],
        head: &str,
        first_tokens: &mut impl FnMut(&str, &[String]) -> Result<Vec<u32>, Error>,
    ) -> Result<Pack, Error> {
        let mut pack = Pack {
            ids: Vec::new(),
            groups: Vec::new(),
            readouts: Vec::with_capacity(questions.len()),
            has_media: !req.media.is_empty(),
        };
        for (index, question) in questions.iter().enumerate() {
            let options = question.options_with(&RULES);
            let labels = labels(question.kind, &options, |s| {
                self.tokenizer.encode(s, false, false)
            })
            .map_err(|what| Error::Question {
                id: question.id.clone(),
                what,
            })?;
            let suffix_prompt =
                self.render(question, &Json::Null, &options, &labels, req.media.len())?;
            let layout_error = || Error::Question {
                id: question.id.clone(),
                what: "unexpected layout of the d1 SystemOne prompt".into(),
            };
            let suffix = suffix_prompt.strip_prefix(head).ok_or_else(layout_error)?;

            let count = if index == 0 {
                let count = self.tokenizer.encode(suffix, false, true).len();
                let first = if req.state == Json::Null {
                    suffix_prompt
                } else {
                    self.render(question, &req.state, &options, &labels, req.media.len())?
                };
                if pack.has_media {
                    let placeholders = first.matches(MEDIA_MARKER).count();
                    if placeholders != req.media.len() {
                        return Err(Error::PlaceholderInText {
                            placeholders,
                            images: req.media.len(),
                        });
                    }
                }
                pack.ids = first_tokens(&first, &req.media)?;
                if count >= pack.ids.len() {
                    return Err(layout_error());
                }
                pack.groups.resize(pack.ids.len() - count, 0);
                count
            } else {
                let text = if req.state == Json::Null {
                    suffix.to_owned()
                } else {
                    format!("{QUESTION_HEADER}{suffix}")
                };
                let tokens = self.tokenizer.encode(text, false, true);
                let count = tokens.len();
                pack.ids.extend(tokens);
                count
            };
            if count == 0 {
                return Err(layout_error());
            }
            let group = u8::try_from(index + 1).expect("a pack holds at most 16 questions");
            pack.groups.extend(std::iter::repeat_n(group, count));
            pack.readouts.push(QuestionReadout {
                id: question.id.clone(),
                kind: question.kind,
                options,
                position: pack.ids.len() - 1,
                label_tokens: labels.into_iter().map(|label| label.tokens).collect(),
            });
        }
        Ok(pack)
    }

    fn render(
        &self,
        question: &Question,
        state: &Json,
        options: &[Opt],
        labels: &[Label],
        media: usize,
    ) -> Result<String, Error> {
        let mut input = template_input(
            question,
            state,
            options
                .iter()
                .zip(labels.iter().map(|label| label.text.as_str())),
            false,
        )?;
        for value in input.values_mut() {
            self.quote(value, media > 0);
        }
        input.insert(
            "images".into(),
            Value::Array(vec![Value::String(MEDIA_MARKER.into()); media]),
        );
        self.template
            .render_with(&input, Floats::Cpp)
            .map_err(|e| Error::Question {
                id: question.id.clone(),
                what: format!("d1 systemone template: {e}"),
            })
    }

    fn quote(&self, value: &mut Value, has_media: bool) {
        match value {
            Value::String(text) => {
                self.break_controls(text);
                if has_media && text.contains(MEDIA_MARKER) {
                    *text = text.replace(MEDIA_MARKER, " ");
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.quote(item, has_media);
                }
            }
            Value::Object(map) => {
                for (mut key, mut item) in std::mem::take(map) {
                    self.break_controls(&mut key);
                    self.quote(&mut item, has_media);
                    map.insert(key, item);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }

    fn break_controls(&self, text: &mut String) {
        // A spelling can overlap another at either end, so check again after inserting the marks.
        loop {
            let mut rest = text.as_str();
            let mut out = String::new();
            while let Some((offset, spelling)) = rest.char_indices().find_map(|(i, _)| {
                self.control
                    .iter()
                    .filter_map(|&id| self.tokenizer.text(id))
                    .find(|spelling| rest[i..].starts_with(spelling))
                    .map(|spelling| (i, spelling))
            }) {
                let cut = offset + spelling.chars().next().map_or(0, char::len_utf8);
                out.push_str(&rest[..cut]);
                out.push(ZWSP);
                out.push_str(&rest[cut..offset + spelling.len()]);
                rest = &rest[offset + spelling.len()..];
            }
            if out.is_empty() {
                return;
            }
            out.push_str(rest);
            *text = out;
        }
    }

    /// Read a pack's answers in order. `logit(position, token_id)` supplies selected LM-head logits
    /// and may return `None` for a missing position or token.
    pub fn answers(
        &self,
        pack: &Pack,
        mut logit: impl FnMut(usize, u32) -> Option<f32>,
    ) -> Result<Vec<(String, Json)>, Error> {
        pack.readouts
            .iter()
            .map(|readout| {
                let n = readout.options.len();
                let scores = readout
                    .label_tokens
                    .iter()
                    .enumerate()
                    .map(|(option, tokens)| {
                        let score =
                            max_logit(&readout.id, tokens, |id| logit(readout.position, id))?;
                        let bias = if readout.kind == Kind::Score {
                            self.score_bias[n].get(option).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        Ok(f64::from(score) + bias)
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if !top.is_finite() {
                    return Err(Error::Logits(format!(
                        "{}: no finite label logits",
                        readout.id
                    )));
                }
                let temperature = pack
                    .has_media
                    .then(|| self.temperatures.get("image"))
                    .flatten()
                    .unwrap_or_else(|| {
                        self.temperatures
                            .for_kind(readout.kind, temperature_bucket(n))
                    });
                let probs: Vec<_> =
                    softmax_shifted(scores.into_iter().map(|x| x - top), temperature).collect();
                Ok((
                    readout.id.clone(),
                    format_answer(readout.kind, &readout.options, &probs, Readout::MedianLevel),
                ))
            })
            .collect()
    }
}

fn temperature_bucket(options: usize) -> &'static str {
    match options {
        0..=2 => "2",
        3..=5 => "3_5",
        6..=10 => "6_10",
        _ => "11",
    }
}

fn read_score_bias(split: &Split) -> Result<[Vec<f64>; 11], Error> {
    let mut biases = std::array::from_fn(|_| Vec::new());
    let prefix = split.arch_key("decision.score_bias.");
    for (key, value) in split.iter_kv() {
        let Some(suffix) = key.strip_prefix(&prefix) else {
            continue;
        };
        let invalid = || Error::Label(format!("invalid d1 score bias {key} = {value:?}"));
        let (levels, level) = suffix.split_once('.').ok_or_else(invalid)?;
        let n = levels
            .parse::<usize>()
            .ok()
            .filter(|n| (2..=255).contains(n))
            .ok_or_else(invalid)?;
        let level = level
            .parse::<usize>()
            .ok()
            .filter(|&level| level < n)
            .ok_or_else(invalid)?;
        let bias = value
            .as_f32()
            .map(crate::label::llama_float)
            .filter(|v| v.is_finite())
            .ok_or_else(invalid)?;
        if let Some(biases) = biases.get_mut(n) {
            biases.resize(n, 0.0);
            biases[level] = f64::from(bias);
        }
    }
    Ok(biases)
}

#[cfg(test)]
mod tests;
