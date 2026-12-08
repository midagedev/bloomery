//! The keys a reader accepts in a checkpoint's JSON object, each with the values it allows. A key
//! the table does not name is refused by name, so a setting no reader honors cannot pass unread.

use serde_json::Value as Json;

/// What one key of an object may hold.
#[derive(Clone, Copy, Debug)]
pub enum Rule {
    /// Read and checked by the reader that owns the table.
    Read,
    /// Absent, or one of these values (a JSON array).
    Only(&'static str),
    /// Present, and one of these values (a JSON array).
    Need(&'static str),
    /// Any value of this type; the reason says why no result depends on it.
    Ignore(Type, &'static str),
}

/// The JSON type of an ignored key.
#[derive(Clone, Copy, Debug)]
pub enum Type {
    Bool,
    Number,
    String,
    Object,
}

impl Type {
    fn holds(self, v: &Json) -> bool {
        match self {
            Type::Bool => v.is_boolean(),
            Type::Number => v.is_number(),
            Type::String => v.is_string(),
            Type::Object => v.is_object(),
        }
    }
}

/// One table: each key and its rule.
pub type Fields = [(&'static str, Rule)];

/// Standard Hugging Face `PretrainedConfig` / hub / training / generation-default
/// metadata keys that never alter forward-pass math. When a reader's own `tables`
/// explicitly specify a rule for any of these keys, the reader's rule takes
/// precedence; otherwise they are tolerated automatically so real-world
/// fine-tunes and newer `transformers` releases do not fail on harmless metadata.
pub const COMMON_META_KEYS: &[&str] = &[
    "_name_or_path",
    "transformers_version",
    "auto_map",
    "model_id",
    "finetuning_task",
    "id2label",
    "label2id",
    "task_specific_params",
    "problem_type",
    "pruned_heads",
    "return_dict",
    "output_attentions",
    "output_hidden_states",
    "torchscript",
    "use_bfloat16",
    "tf_legacy_loss",
    "tokenizer_class",
    "prefix",
    "sep_token_id",
    "pad_token_id",
    "decoder_start_token_id",
    "bad_words_ids",
    "force_words_ids",
    "max_length",
    "min_length",
    "do_sample",
    "early_stopping",
    "temperature",
    "top_k",
    "top_p",
    "typical_p",
    "repetition_penalty",
    "length_penalty",
    "no_repeat_ngram_size",
    "encoder_no_repeat_ngram_size",
    "diversity_penalty",
    "forced_bos_token_id",
    "forced_eos_token_id",
    "remove_invalid_values",
    "exponential_decay_length_penalty",
    "suppress_tokens",
    "begin_suppress_tokens",
    "use_cache",
    "initializer_range",
    "attention_dropout",
    "dropout",
    "hidden_dropout",
    "classifier_dropout",
    "unsloth_fixed",
    "unsloth_version",
    "quantization_metadata",
];

/// Refuse, by `path` and key, a key of the object `value` that neither `tables` nor
/// [`COMMON_META_KEYS`] names, and any value whose rule in `tables` does not allow it.
///
/// # Errors
///
/// `value` that is not an object, an unknown non-metadata key, a value outside an `Only` or
/// `Need` list, an absent `Need` key, and an ignored key of another type.
pub fn check(value: &Json, path: &str, tables: &[&Fields]) -> Result<(), String> {
    let unknown = check_inner(value, path, tables)?;
    if let Some(first) = unknown.first() {
        return Err(format!("{path}.{first} is not a key this converter reads"));
    }
    Ok(())
}

/// Like [`check`], enforcing every math/type rule in `tables` (`Rule::Only`, `Rule::Need`,
/// `Rule::Ignore`) while returning any unknown non-metadata keys as warnings instead of
/// refusing the checkpoint.
pub fn check_permissive(
    value: &Json,
    path: &str,
    tables: &[&Fields],
) -> Result<Vec<String>, String> {
    check_inner(value, path, tables)
}

fn check_inner(value: &Json, path: &str, tables: &[&Fields]) -> Result<Vec<String>, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("{path} is not an object"))?;
    let rule = |key: &str| {
        tables
            .iter()
            .flat_map(|t| t.iter())
            .find(|(k, _)| *k == key)
            .map(|&(_, r)| r)
    };
    let mut unknown = Vec::new();
    for (key, v) in object {
        match rule(key) {
            Some(Rule::Read) => {}
            Some(Rule::Only(allowed) | Rule::Need(allowed)) => allow(path, key, v, allowed)?,
            Some(Rule::Ignore(ty, _)) if ty.holds(v) => {}
            Some(Rule::Ignore(ty, _)) => return Err(format!("{path}.{key} {v} is not a {ty:?}")),
            None if COMMON_META_KEYS.contains(&key.as_str()) => {}
            None => unknown.push(key.clone()),
        }
    }
    for (key, rule) in tables.iter().flat_map(|t| t.iter()) {
        if matches!(rule, Rule::Need(_)) && !object.contains_key(*key) {
            return Err(format!("{path}.{key} is missing"));
        }
    }
    Ok(unknown)
}

fn allow(path: &str, key: &str, v: &Json, allowed: &str) -> Result<(), String> {
    let allowed: Json = serde_json::from_str(allowed).expect("a schema's values are JSON");
    let list = allowed.as_array().expect("a schema's values are a list");
    if list.contains(v) {
        return Ok(());
    }
    Err(format!(
        "{path}.{key} {v} is unsupported; supported: {allowed}"
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const TABLE: &Fields = &[
        ("hidden_act", Rule::Need(r#"["silu"]"#)),
        ("attention_bias", Rule::Only("[false]")),
    ];

    #[test]
    fn common_meta_keys_pass_while_math_rules_and_unknown_structural_keys_stay_checked() {
        // Common HF/Unsloth metadata keys pass even when unlisted in TABLE.
        let ok = json!({
            "hidden_act": "silu",
            "transformers_version": "4.55.0",
            "unsloth_fixed": true,
            "_name_or_path": "org/finetune",
            "auto_map": {"AutoModel": "modeling.Custom"}
        });
        assert!(check(&ok, "config.json", &[TABLE]).is_ok());

        // Math-rule violations are still strictly refused in both check and check_permissive.
        let bad_act = json!({"hidden_act": "gelu", "transformers_version": "4.55.0"});
        assert!(check(&bad_act, "config.json", &[TABLE]).is_err());
        assert!(check_permissive(&bad_act, "config.json", &[TABLE]).is_err());

        // Unknown structural keys are refused by check and surfaced by check_permissive.
        let unknown = json!({"hidden_act": "silu", "hc_count": 4});
        assert!(
            check(&unknown, "config.json", &[TABLE])
                .unwrap_err()
                .contains("hc_count")
        );
        assert_eq!(
            check_permissive(&unknown, "config.json", &[TABLE]).unwrap(),
            vec!["hc_count".to_string()]
        );
    }
}
