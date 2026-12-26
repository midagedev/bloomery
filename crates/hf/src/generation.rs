//! A checkpoint's sampling defaults (`generation_config.json`) as GGUF's `general.sampling.*` keys, which a server
//! starts every request from ([`gguf::sampling::General`]).
//!
//! | `generation_config.json` | GGUF |
//! |---|---|
//! | `temperature` | `general.sampling.temp`, f32 |
//! | `top_k` | `general.sampling.top_k`, i32 |
//! | `top_p` | `general.sampling.top_p`, f32 |
//!
//! These are llama.cpp's converter's names and types. A folder that names none of them, or none at all, gives none, and
//! the server's own defaults stand. A file whose `do_sample` is `false` gives none either: its publisher's default
//! is the argmax, and the numbers beside it are not used by Hugging Face's generate.

use std::path::Path;

use gguf::Value;
use gguf::sampling::{TEMP, TOP_K, TOP_P};
use serde_json::Value as Json;

use crate::vocab::Error;

/// The file the keys are read from.
pub const FILE: &str = "generation_config.json";

/// The `general.sampling.*` keys of the folder `dir`, in the table's order.
///
/// # Errors
///
/// A file that cannot be read or is not a JSON object, and a value the key does not hold, by name: a temperature or a
/// `top_p` that is no finite number, a `top_k` that is no whole number of 32 bits.
pub fn sampling(dir: &Path) -> Result<Vec<(String, Value)>, Error> {
    match crate::read_json(dir, FILE, Error::Io, Error::Json)? {
        Some(config) => of_config(&config).map_err(Error::Vocab),
        None => Ok(vec![]),
    }
}

fn of_config(config: &Json) -> Result<Vec<(String, Value)>, String> {
    let config = config
        .as_object()
        .ok_or_else(|| format!("{FILE} is not an object"))?;
    if config.get("do_sample") == Some(&Json::Bool(false)) {
        return Ok(vec![]);
    }
    let mut keys = vec![];
    for (name, key) in [("temperature", TEMP), ("top_k", TOP_K), ("top_p", TOP_P)] {
        let Some(v) = config.get(name) else { continue };
        let value = if key == TOP_K {
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .map(Value::I32)
        } else {
            v.as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite())
                .map(Value::F32)
        };
        let value = value.ok_or_else(|| {
            let wanted = if key == TOP_K {
                "a whole number of 32 bits"
            } else {
                "a finite number"
            };
            format!("{FILE}.{name} {v} is not {wanted}")
        })?;
        keys.push((key.to_string(), value));
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Ling 3.3 Flash's file as published: its three sampling values reach the keys a server reads, at their numbers.
    /// Mutant: a key left out, or `top_k` as a float (which the reader refuses).
    #[test]
    fn the_publishers_defaults_are_the_keys_a_server_reads() {
        let keys = of_config(&json!({
            "bos_token_id": 156891,
            "do_sample": true,
            "eos_token_id": [156892, 156895],
            "pad_token_id": 156892,
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95
        }))
        .unwrap();
        let read = gguf::sampling::General::read_with(|key| {
            keys.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        })
        .unwrap();
        assert_eq!(
            read,
            gguf::sampling::General {
                temp: Some(1.0),
                top_k: Some(20),
                top_p: Some(0.95),
                ..Default::default()
            }
        );
        assert_eq!(keys.len(), 3, "and no other key");
    }

    /// Only what the file names is written, an integer temperature is a number, and a file that asks for the argmax
    /// names no default to draw by.
    #[test]
    fn a_key_is_written_only_for_a_value_the_file_names() {
        assert_eq!(of_config(&json!({"eos_token_id": 2})), Ok(vec![]));
        assert_eq!(
            of_config(&json!({"temperature": 1, "top_k": -1})),
            Ok(vec![
                (TEMP.to_string(), Value::F32(1.0)),
                (TOP_K.to_string(), Value::I32(-1))
            ])
        );
        assert_eq!(
            of_config(&json!({"do_sample": false, "temperature": 0.6, "top_p": 0.9})),
            Ok(vec![])
        );
    }

    /// A value the key cannot hold is refused by the file's name and the key's.
    #[test]
    fn a_value_a_key_cannot_hold_is_refused_by_name() {
        for (config, says) in [
            (
                json!({"temperature": "hot"}),
                "generation_config.json.temperature \"hot\"",
            ),
            (json!({"top_p": 1e60}), "generation_config.json.top_p"),
            (json!({"top_k": 20.5}), "generation_config.json.top_k 20.5"),
            (json!({"top_k": 1u64 << 40}), "a whole number of 32 bits"),
            (json!([]), "generation_config.json is not an object"),
        ] {
            let e = of_config(&config).unwrap_err();
            assert!(e.contains(says), "{config}: {e}");
        }
    }

    /// A folder without the file gives no key, and one with it gives the file's.
    #[test]
    fn a_folder_without_the_file_gives_no_key() {
        let dir = std::env::temp_dir().join(format!("hf-generation-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(sampling(&dir).unwrap(), vec![]);
        std::fs::write(dir.join(FILE), r#"{"top_p":0.99}"#).unwrap();
        assert_eq!(
            sampling(&dir).unwrap(),
            vec![(TOP_P.to_string(), Value::F32(0.99))]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
