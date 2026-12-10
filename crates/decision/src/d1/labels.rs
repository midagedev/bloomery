use std::collections::BTreeSet;

use crate::Error;
use crate::label::Labels;
use crate::request::{Kind, Opt};

pub(super) struct Label {
    pub(super) text: String,
    pub(super) tokens: Vec<u32>,
}

/// The vocabulary-dependent codes in b12774's `d1_labels`, in option order.
pub(super) fn labels(
    kind: Kind,
    options: &[Opt],
    mut encode: impl FnMut(&str) -> Vec<u32>,
) -> Result<Vec<Label>, String> {
    if kind != Kind::Choice {
        return options
            .iter()
            .map(|option| {
                let forms: &[&str] = match (kind, option.id.as_str()) {
                    (Kind::Score, digit) => &[digit],
                    (Kind::Noul, "true") => &["yes", "Yes", "YES"],
                    (Kind::Noul, _) => &["no", "No", "NO"],
                    (Kind::Choice, _) => unreachable!("choice has a separate label pool"),
                };
                let mut tokens = Vec::new();
                for form in forms {
                    if let [id] = encode(form)[..]
                        && !tokens.contains(&id)
                    {
                        tokens.push(id);
                    }
                }
                if tokens.is_empty() {
                    return Err(format!(
                        "decision label is not a single token: {}",
                        option.id
                    ));
                }
                Ok(Label {
                    text: option.id.clone(),
                    tokens,
                })
            })
            .collect();
    }

    let letters = options
        .iter()
        .all(|option| matches!(option.id.as_bytes(), [letter] if letter.is_ascii_alphabetic()));
    let mut codes = Labels::codes();
    let mut used = BTreeSet::new();
    let mut result = Vec::with_capacity(options.len());
    for option in options {
        let code = if letters {
            option.id.clone()
        } else {
            codes
                .next()
                .ok_or_else(|| format!("no label code for {} options", options.len()))?
        };
        let mut take = |code: String| {
            let [id] = encode(&code)[..] else { return None };
            if !used.insert(id) {
                return None;
            }
            let mut tokens = vec![id];
            if let [spaced] = encode(&format!(" {code}"))[..]
                && spaced != id
            {
                tokens.push(spaced);
            }
            Some(Label { text: code, tokens })
        };
        let label = take(code)
            .or_else(|| fallback_codes().find_map(take))
            .ok_or_else(|| format!("no single-token label left for {} options", options.len()))?;
        result.push(label);
    }
    Ok(result)
}

fn fallback_codes() -> impl Iterator<Item = String> {
    Labels::codes()
        .take(26)
        .chain((0..100).map(|i| format!("{i:02}")))
        .chain(('a'..='z').map(String::from))
        .chain((0..200).map(|i| format!("#{i}")))
        .chain(Labels::codes().skip(26))
}

pub(super) fn max_logit(
    id: &str,
    tokens: &[u32],
    mut logit: impl FnMut(u32) -> Option<f32>,
) -> Result<f32, Error> {
    let mut best = f32::NEG_INFINITY;
    for &token in tokens {
        let value = logit(token)
            .ok_or_else(|| Error::Logits(format!("{id}: missing logit for label token {token}")))?;
        if value.is_nan() || value == f32::INFINITY {
            return Err(Error::Logits(format!(
                "{id}: invalid logit {value} for label token {token}"
            )));
        }
        best = best.max(value);
    }
    Ok(best)
}
