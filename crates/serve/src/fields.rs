//! llama-server request fields this server cannot honour, refused by name.
//!
//! llama-server reads request fields that this server has no code for. Left unread, each would be
//! a 200 whose answer is not the one the client asked for: an `n_keep` for a context shift that
//! never happens, a `lora` for an adapter that is never applied. [`TABLE`] lists them: the field,
//! why this server does not do it, and the values that ask for nothing. [`refuse`] reads a request
//! body against it.
//!
//! - A field that is absent or `null` passes.
//! - A field at a value that asks for nothing passes (`n_keep` 0, `tfs_z` 1, `lora` `[]`): a client
//!   such as SillyTavern sends every default, and a refusal there would break it for nothing.
//! - Any other value, whatever its type, is a 400 `"<field> is not supported by this server: <why>"`
//!   with the field as `param`, the shape of the refusals in `api::unserved_samplers`.
//!
//! The check runs in `api::gen_params`, so every route that builds its generation there takes it:
//! `/completion`, `/v1/completions`, `/v1/chat/completions` and `/v1/responses` (which passes the
//! rest of its body to the chat path). `/v1/messages` does not: its conversion to a chat body
//! carries a fixed list of keys, so none of these fields can arrive there.
//!
//! A field no list names is ignored, as in llama-server, but not in silence: [`KNOWN`] lists the
//! keys the request parse reads or accepts, [`TABLE`] the ones it refuses, and [`Unknown::note`]
//! logs each other top-level key once per process, so a misspelling (`temprature`) shows in the
//! server's log (`docs/serving.md` section 2). The response carries nothing of it.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Mutex, PoisonError};

use serde_json::{Map, Value};

/// A 400 for one field: `param` is the field, `message` says why it is refused.
pub(crate) struct Refusal {
    pub(crate) param: &'static str,
    pub(crate) message: String,
}

/// What a neutral value may depend on, beyond the field's own value.
struct Context {
    /// The slots the server runs.
    slots: usize,
}

/// The values of a field that ask for nothing; every other value is refused. A number may be
/// written as an integer or a real (`1` and `1.0`).
enum Neutral {
    /// Exactly these numbers.
    Is(&'static [f64]),
    /// This number and every one above it.
    AtLeast(f64),
    /// This number and every one below it.
    AtMost(f64),
    /// Every number below this one.
    Below(f64),
    /// `false`.
    False,
    /// An empty array.
    Empty,
    /// What `text` says, which needs the request or the server beyond the field.
    When {
        text: &'static str,
        holds: fn(&Value, &Context) -> bool,
    },
}

impl Neutral {
    fn holds(&self, v: &Value, c: &Context) -> bool {
        match self {
            Neutral::Is(ns) => v.as_f64().is_some_and(|x| ns.contains(&x)),
            Neutral::AtLeast(n) => v.as_f64().is_some_and(|x| x >= *n),
            Neutral::AtMost(n) => v.as_f64().is_some_and(|x| x <= *n),
            Neutral::Below(n) => v.as_f64().is_some_and(|x| x < *n),
            Neutral::False => v.as_bool() == Some(false),
            Neutral::Empty => v.as_array().is_some_and(Vec::is_empty),
            Neutral::When { holds, .. } => holds(v, c),
        }
    }
}

impl fmt::Display for Neutral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Neutral::Is(ns) => {
                let ns: Vec<String> = ns.iter().map(f64::to_string).collect();
                f.write_str(&ns.join(" or "))
            }
            Neutral::AtLeast(n) => write!(f, "{n} or more"),
            Neutral::AtMost(n) => write!(f, "{n} or less"),
            Neutral::Below(n) => write!(f, "below {n}"),
            Neutral::False => f.write_str("false"),
            Neutral::Empty => f.write_str("[]"),
            Neutral::When { text, .. } => f.write_str(text),
        }
    }
}

/// One field this server refuses.
struct Field {
    /// The request key, as llama-server spells it.
    name: &'static str,
    /// Why this server does not do what the field asks: a clause that follows `<name> is not
    /// supported by this server: `.
    why: &'static str,
    /// The values that ask for nothing. `null` and an absent field always pass.
    neutral: Neutral,
}

/// `id_slot`: -1 is any slot. 0 is the one slot of a server that runs one, which is where the
/// request runs.
fn slot_is_the_only_one(v: &Value, c: &Context) -> bool {
    match v.as_f64() {
        Some(n) => n == -1.0 || (n == 0.0 && c.slots == 1),
        None => false,
    }
}

/// The fields, in the order [`refuse`] reads them.
const TABLE: &[Field] = &[
    Field {
        name: "n_cmpl",
        why: "one request makes one completion; ask for several with n on /v1/completions or \
              /v1/chat/completions",
        neutral: Neutral::Is(&[1.0]),
    },
    Field {
        name: "response_fields",
        why: "an answer always carries every field",
        neutral: Neutral::Empty,
    },
    Field {
        name: "lora",
        why: "no LoRA adapter is loaded or applied",
        neutral: Neutral::Empty,
    },
    Field {
        name: "n_cache_reuse",
        why: "a prompt reuses the prefix a slot already holds, not chunks shifted from elsewhere \
              in it",
        neutral: Neutral::Is(&[0.0]),
    },
    Field {
        name: "t_max_predict_ms",
        why: "generation has no time limit; bound it with n_predict",
        neutral: Neutral::AtMost(0.0),
    },
    Field {
        name: "grammar_lazy",
        why: "no grammar is served, so none can start at a trigger (use response_format or \
              tool_choice)",
        neutral: Neutral::False,
    },
    Field {
        name: "grammar_triggers",
        why: "no grammar is served, so none can start at a trigger (use response_format or \
              tool_choice)",
        neutral: Neutral::Empty,
    },
    Field {
        name: "n_indent",
        why: "no generation stops on a line's indentation",
        neutral: Neutral::Is(&[0.0]),
    },
    Field {
        name: "thinking_forced_open",
        why: "whether a reasoning span is open is read from the prompt, not set by the request",
        neutral: Neutral::False,
    },
    Field {
        name: "parse_tool_calls",
        why: "tool calls are parsed on the chat routes, from the request's tools",
        neutral: Neutral::False,
    },
    Field {
        name: "image_data",
        why: "an image is sent as an image part of a chat message; a /completion prompt takes none",
        neutral: Neutral::Empty,
    },
    Field {
        name: "n_keep",
        why: "the context is never shifted, so a generation ends at the context's end",
        neutral: Neutral::Is(&[0.0]),
    },
    Field {
        name: "n_discard",
        why: "the context is never shifted, so a generation ends at the context's end",
        neutral: Neutral::Is(&[0.0]),
    },
    Field {
        name: "min_keep",
        why: "top_p and min_p keep at least one token and take no larger minimum",
        neutral: Neutral::Is(&[0.0, 1.0]),
    },
    Field {
        name: "tfs_z",
        why: "tail-free sampling was removed from llama.cpp's sampler chain and this server has none",
        neutral: Neutral::AtLeast(1.0),
    },
    Field {
        name: "adaptive_target",
        why: "the adaptive-p sampler is not in the sampler chain",
        neutral: Neutral::Below(0.0),
    },
    Field {
        name: "id_slot",
        why: "a slot is chosen by the longest prefix it shares with the request, not by number",
        neutral: Neutral::When {
            text: "-1, or 0 on a server of one slot",
            holds: slot_is_the_only_one,
        },
    },
];

/// The first field of `o` in [`TABLE`] that is set to something this server does not do, as a
/// refusal naming it. `slots` is the server's `--parallel`.
pub(crate) fn refuse(o: &Map<String, Value>, slots: usize) -> Result<(), Refusal> {
    let context = Context { slots };
    for field in TABLE {
        if let Some(v) = o.get(field.name).filter(|v| !v.is_null())
            && !field.neutral.holds(v, &context)
        {
            return Err(Refusal {
                param: field.name,
                message: format!(
                    "{} is not supported by this server: {}",
                    field.name, field.why
                ),
            });
        }
    }
    Ok(())
}

/// The top-level request keys the generation routes read, or accept on purpose and do nothing
/// with (the standard OpenAI and llama-server request fields), sorted. A key in neither this list
/// nor [`TABLE`] is a misspelling or a client's own field, and [`Unknown::note`] logs it. A test
/// holds that every key `api.rs` reads from a request body is here, so a reader added without its
/// key turns it red.
const KNOWN: &[&str] = &[
    "adaptive_decay",
    "add_generation_prompt",
    "add_special",
    "audio",
    "background",
    "best_of",
    "cache",
    "cache_key",
    "cache_prompt",
    "chat_template_kwargs",
    "dry_allowed_length",
    "dry_base",
    "dry_multiplier",
    "dry_penalty_last_n",
    "dry_sequence_breakers",
    "dynatemp_exponent",
    "dynatemp_range",
    "echo",
    "enable_thinking",
    "frequency_penalty",
    "function_call",
    "functions",
    "grammar",
    "ignore_eos",
    "include",
    "input",
    "instructions",
    "json_schema",
    "logit_bias",
    "logprobs",
    "max_completion_tokens",
    "max_output_tokens",
    "max_tokens",
    "messages",
    "metadata",
    "min_p",
    "mirostat",
    "mirostat_eta",
    "mirostat_tau",
    "modalities",
    "model",
    "n",
    "n_predict",
    "n_probs",
    "output_lang",
    "output_lang_bias",
    "output_lang_gloss",
    "output_lang_scope",
    "parallel_tool_calls",
    "penalize_nl",
    "post_sampling_probs",
    "prediction",
    "presence_penalty",
    "previous_response_id",
    "prompt",
    "prompt_cache_key",
    "reasoning",
    "reasoning_budget",
    "reasoning_effort",
    "reasoning_format",
    "reasoning_loop",
    "repeat_last_n",
    "repeat_penalty",
    "response_format",
    "return_progress",
    "return_prompt_ids",
    "return_tokens",
    "safety_identifier",
    "samplers",
    "seed",
    "service_tier",
    "stop",
    "store",
    "stream",
    "stream_options",
    "suffix",
    "temperature",
    "text",
    "timings_per_token",
    "tool_choice",
    "tools",
    "top_k",
    "top_logprobs",
    "top_n_sigma",
    "top_p",
    "truncation",
    "typical_p",
    "user",
    "verbosity",
    "web_search_options",
    "with_pieces",
    "xtc_probability",
    "xtc_threshold",
];

/// Whether `key` is one a request may carry: read or accepted ([`KNOWN`]) or refused by value
/// ([`TABLE`]).
fn is_known(key: &str) -> bool {
    KNOWN.binary_search(&key).is_ok() || TABLE.iter().any(|f| f.name == key)
}

/// Distinct unknown keys logged before the log stops naming them.
const MAX_LOGGED: usize = 64;

/// Characters of a key the log line shows: a client controls the key, so it is cut here and its
/// escapes are written out (`{:?}`), and no line is longer than the cut makes it.
const MAX_KEY_CHARS: usize = 48;

/// The unknown top-level keys of generation requests, each logged once per process. The set of
/// keys already logged is bounded by [`MAX_LOGGED`]: past it one line says so and the log stays
/// quiet, so a client that sends a fresh key every request cannot grow it or the log.
#[derive(Debug, Default)]
pub(crate) struct Unknown {
    seen: Mutex<Seen>,
}

#[derive(Debug, Default)]
struct Seen {
    keys: BTreeSet<String>,
    /// The line that says the set is full has been written.
    full: bool,
}

impl Unknown {
    /// Logs, on stderr, each key of `o` that is neither known nor refused and that this process has
    /// not logged before.
    pub(crate) fn note(&self, o: &Map<String, Value>) {
        self.note_with(o, |line| eprintln!("bloomery-serve: {line}"));
    }

    /// The keys logged so far, as shown.
    #[cfg(test)]
    pub(crate) fn logged_keys(&self) -> Vec<String> {
        let seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.keys.iter().cloned().collect()
    }

    fn note_with(&self, o: &Map<String, Value>, mut log: impl FnMut(&str)) {
        for key in o.keys().filter(|k| !is_known(k)) {
            let shown = match key.char_indices().nth(MAX_KEY_CHARS) {
                Some((at, _)) => format!("{}...", &key[..at]),
                None => key.clone(),
            };
            let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
            if seen.keys.contains(&shown) {
                continue;
            }
            if seen.keys.len() >= MAX_LOGGED {
                if !std::mem::replace(&mut seen.full, true) {
                    log(&format!(
                        "warn: {MAX_LOGGED} distinct unknown request fields are logged; \
                         later ones are ignored without a line"
                    ));
                }
                continue;
            }
            seen.keys.insert(shown.clone());
            drop(seen);
            log(&format!(
                "warn: request field {shown:?} is not one this server reads or refuses, so it is \
                 ignored (a misspelled name? the known ones are in crates/serve/src/fields.rs)"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::{Value, json};

    use super::{KNOWN, MAX_KEY_CHARS, MAX_LOGGED, Neutral, TABLE, Unknown, is_known, refuse};

    /// Every field the table must hold, with a value that asks for something: the table's names
    /// are checked against this list, so a row that is dropped (or added) turns a test red, and
    /// each value is refused by `refuse` itself.
    fn refused() -> Vec<(&'static str, Value)> {
        vec![
            ("n_cmpl", json!(2)),
            ("response_fields", json!(["content"])),
            ("lora", json!([{"id": 0, "scale": 1.0}])),
            ("n_cache_reuse", json!(256)),
            ("t_max_predict_ms", json!(2000)),
            ("grammar_lazy", json!(true)),
            (
                "grammar_triggers",
                json!([{"type": 0, "value": "<tool_call>"}]),
            ),
            ("n_indent", json!(4)),
            ("thinking_forced_open", json!(true)),
            ("parse_tool_calls", json!(true)),
            ("image_data", json!([{"data": "AAAA", "id": 1}])),
            ("n_keep", json!(64)),
            ("n_discard", json!(128)),
            ("min_keep", json!(2)),
            ("tfs_z", json!(0.9)),
            ("adaptive_target", json!(0.5)),
            ("id_slot", json!(1)),
        ]
    }

    /// The values that ask for nothing, per field, written out here and not read from the table.
    fn neutral() -> Vec<(&'static str, Value)> {
        vec![
            ("n_cmpl", json!(1)),
            ("n_cmpl", json!(1.0)),
            ("response_fields", json!([])),
            ("lora", json!([])),
            ("n_cache_reuse", json!(0)),
            ("t_max_predict_ms", json!(0)),
            ("t_max_predict_ms", json!(-1)),
            ("grammar_lazy", json!(false)),
            ("grammar_triggers", json!([])),
            ("n_indent", json!(0)),
            ("thinking_forced_open", json!(false)),
            ("parse_tool_calls", json!(false)),
            ("image_data", json!([])),
            ("n_keep", json!(0)),
            ("n_discard", json!(0)),
            ("min_keep", json!(0)),
            ("min_keep", json!(1)),
            ("tfs_z", json!(1.0)),
            ("tfs_z", json!(1)),
            ("tfs_z", json!(2.5)),
            ("adaptive_target", json!(-1.0)),
            ("adaptive_target", json!(-0.5)),
            ("id_slot", json!(-1)),
            ("id_slot", json!(0)),
        ]
    }

    fn body(field: &str, v: &Value) -> serde_json::Map<String, Value> {
        let mut o = serde_json::Map::new();
        o.insert(field.to_owned(), v.clone());
        o
    }

    #[test]
    fn the_table_holds_the_listed_fields_and_no_other() {
        let mut table: Vec<&str> = TABLE.iter().map(|f| f.name).collect();
        let mut listed: Vec<&str> = refused().iter().map(|(k, _)| *k).collect();
        table.sort_unstable();
        listed.sort_unstable();
        assert_eq!(
            table, listed,
            "a field of the table without a refusing value in refused(), or the reverse"
        );
        let mut deduped = table.clone();
        deduped.dedup();
        assert_eq!(table, deduped, "a field is in the table twice");
    }

    #[test]
    fn each_why_is_one_clause_without_a_full_stop() {
        for f in TABLE {
            assert!(!f.why.is_empty(), "{}: no reason", f.name);
            assert!(
                !f.why.ends_with('.') && f.why.len() <= 110,
                "{}: the reason is one short clause, not {:?}",
                f.name,
                f.why
            );
        }
    }

    #[test]
    fn a_value_that_asks_for_something_is_refused_by_name() {
        for (field, v) in &refused() {
            // `id_slot` 1 is no slot of a server of one.
            let r = refuse(&body(field, v), 1)
                .err()
                .unwrap_or_else(|| panic!("{field} {v} was not refused"));
            assert_eq!(r.param, *field);
            assert!(
                r.message
                    .starts_with(&format!("{field} is not supported by this server: ")),
                "{}",
                r.message
            );
            assert!(!r.message.ends_with(": "), "no reason in {}", r.message);
        }
    }

    #[test]
    fn a_value_that_asks_for_nothing_passes() {
        for (field, v) in &neutral() {
            assert!(
                refuse(&body(field, v), 1).is_ok(),
                "{field} {v} was refused"
            );
        }
        for f in TABLE {
            assert!(
                refuse(&body(f.name, &Value::Null), 4).is_ok(),
                "{} null was refused",
                f.name
            );
        }
        assert!(refuse(&serde_json::Map::new(), 1).is_ok());
    }

    #[test]
    fn every_neutral_value_of_the_list_is_one_the_table_names() {
        // The two lists are the same fields: a neutral value written for a field the table does
        // not hold would pass for want of a row.
        for (field, _) in &neutral() {
            assert!(TABLE.iter().any(|f| f.name == *field), "{field}");
        }
        for f in TABLE {
            assert!(
                neutral().iter().any(|(k, _)| *k == f.name),
                "{} has no neutral value tested",
                f.name
            );
            assert!(!f.neutral.to_string().is_empty(), "{}", f.name);
        }
    }

    #[test]
    fn a_value_of_another_type_is_refused_not_passed() {
        for (field, v) in [
            ("n_cmpl", json!("1")),
            ("n_keep", json!("0")),
            ("tfs_z", json!("1.0")),
            ("lora", json!({})),
            ("grammar_lazy", json!(0)),
            ("response_fields", json!("")),
            ("id_slot", json!("0")),
        ] {
            assert!(refuse(&body(field, &v), 1).is_err(), "{field} {v} passed");
        }
    }

    #[test]
    fn the_numbers_cut_where_the_table_says() {
        let edge = |field: &str, v: Value| refuse(&body(field, &v), 1).is_ok();
        // At least 1 passes, below it does not.
        assert!(edge("tfs_z", json!(1.0)) && !edge("tfs_z", json!(0.999)));
        // At most 0 passes, above it does not.
        assert!(edge("t_max_predict_ms", json!(0)) && !edge("t_max_predict_ms", json!(1)));
        // Below 0 passes; 0 is a target, which turns the sampler on.
        assert!(edge("adaptive_target", json!(-0.01)) && !edge("adaptive_target", json!(0.0)));
        // 0 and 1 pass, nothing beside them does.
        assert!(edge("min_keep", json!(1)) && !edge("min_keep", json!(2)));
        assert!(!edge("min_keep", json!(-1)));
        // Exactly the default passes, in both directions.
        assert!(!edge("n_cmpl", json!(0)) && !edge("n_cmpl", json!(2)));
        assert!(!edge("n_keep", json!(-1)) && !edge("n_keep", json!(1)));
    }

    #[test]
    fn id_slot_zero_is_a_slot_only_on_a_server_of_one() {
        let zero = json!({"id_slot": 0});
        let zero = zero.as_object().expect("an object");
        assert!(refuse(zero, 1).is_ok());
        assert_eq!(refuse(zero, 2).err().map(|r| r.param), Some("id_slot"));
        let any = json!({"id_slot": -1});
        assert!(refuse(any.as_object().expect("an object"), 4).is_ok());
        let other = json!({"id_slot": 1});
        assert!(refuse(other.as_object().expect("an object"), 1).is_err());
    }

    #[test]
    fn a_misspelled_or_unknown_field_is_not_the_tables_business() {
        for k in ["temprature", "n_kep", "lora_adapters", "tfs", "slot_id"] {
            assert!(refuse(&body(k, &json!(5)), 1).is_ok(), "{k} was refused");
        }
    }

    #[test]
    fn the_first_field_in_the_table_is_the_one_named() {
        let mut o = serde_json::Map::new();
        o.insert("lora".into(), json!([1]));
        o.insert("n_cmpl".into(), json!(3));
        assert_eq!(refuse(&o, 1).err().map(|r| r.param), Some("n_cmpl"));
    }

    #[test]
    fn a_neutral_value_prints_as_the_values_it_stands_for() {
        assert_eq!(Neutral::Is(&[0.0, 1.0]).to_string(), "0 or 1");
        assert_eq!(Neutral::AtLeast(1.0).to_string(), "1 or more");
        assert_eq!(Neutral::Below(0.0).to_string(), "below 0");
        assert_eq!(Neutral::Empty.to_string(), "[]");
    }

    /// What `note` logs for a body of `keys`, in a fresh log, and then again for the same body.
    fn logged(u: &Unknown, keys: &[&str]) -> Vec<String> {
        let mut o = serde_json::Map::new();
        for k in keys {
            o.insert((*k).to_owned(), json!(1));
        }
        let mut lines = Vec::new();
        u.note_with(&o, |l| lines.push(l.to_owned()));
        lines
    }

    #[test]
    fn the_known_list_is_sorted_and_holds_no_key_twice() {
        assert!(
            KNOWN.windows(2).all(|w| w[0] < w[1]),
            "KNOWN is searched by bisection: sorted, no repeat"
        );
        for f in TABLE {
            assert!(
                !KNOWN.contains(&f.name),
                "{} is in the table and in KNOWN",
                f.name
            );
        }
    }

    /// The typo logs once: the first request that carries it, not the ones after.
    #[test]
    fn a_typo_is_logged_once_and_a_known_field_never() {
        let u = Unknown::default();
        let first = logged(
            &u,
            &["prompt", "temprature", "temperature", "n_keep", "top_p"],
        );
        assert_eq!(first.len(), 1, "{first:?}");
        assert!(first[0].contains("\"temprature\""), "{}", first[0]);
        assert!(first[0].starts_with("warn: "), "{}", first[0]);
        assert!(logged(&u, &["temprature", "prompt"]).is_empty());
        // A second typo is a second line, once.
        assert_eq!(logged(&u, &["temprature", "top_pp"]).len(), 1);
        assert!(logged(&u, &["top_pp"]).is_empty());
        // Every known and every refused key is quiet, on a process that has logged nothing.
        let quiet = Unknown::default();
        let all: Vec<&str> = KNOWN
            .iter()
            .copied()
            .chain(TABLE.iter().map(|f| f.name))
            .collect();
        assert!(logged(&quiet, &all).is_empty());
        assert!(is_known("n_keep") && is_known("samplers") && !is_known("samplerz"));
    }

    /// The key is a client's: cut, escaped, and the set of them bounded.
    #[test]
    fn the_logged_key_is_cut_escaped_and_the_set_is_bounded() {
        let u = Unknown::default();
        let long = "k".repeat(500);
        let lines = logged(&u, &[long.as_str(), "line\nbreak\u{1b}[2J"]);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].len() < 300, "{}", lines[0].len());
        assert!(lines[0].contains(&format!("{}...", "k".repeat(MAX_KEY_CHARS))));
        for l in &lines {
            assert!(!l.contains('\n') && !l.contains('\u{1b}'), "{l:?}");
        }
        assert!(lines[1].contains("line\\nbreak\\u{1b}[2J"), "{}", lines[1]);
        // Past the bound one line says so, and then nothing.
        let u = Unknown::default();
        let keys: Vec<String> = (0..MAX_LOGGED + 20).map(|i| format!("x{i}")).collect();
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let lines = logged(&u, &refs);
        assert_eq!(lines.len(), MAX_LOGGED + 1, "the bound, then one notice");
        assert!(lines[MAX_LOGGED].contains("later ones are ignored"));
        assert!(logged(&u, &refs).is_empty(), "a full set logs nothing more");
    }

    /// Every key `api.rs` reads off a request body is a known one: the readers are
    /// `get_*(o, "key")`, `o.get("key")`, `o.remove("key")` and the same on `b`. A reader added
    /// without its key in [`KNOWN`] (or [`TABLE`]) turns this red, so the log cannot call a field
    /// the server reads a typo. Keys of nested objects are read under other names.
    #[test]
    fn every_key_the_request_parse_reads_is_known() {
        let src = include_str!("api.rs");
        // The code above the test module; and not `/tokenize`'s `content` and `/detokenize`'s
        // `tokens`, which are bodies of routes that generate nothing.
        let src = &src[..src
            .find("\n#[cfg(test)]\nmod tests {")
            .expect("the test module")];
        let mut read = BTreeSet::new();
        for pat in [
            "(o, \"",
            "(b, \"",
            "o.get(\"",
            "b.get(\"",
            "o.remove(\"",
            "b.remove(\"",
            "o.contains_key(\"",
            "b.contains_key(\"",
        ] {
            for (at, _) in src.match_indices(pat) {
                let rest = &src[at + pat.len()..];
                let Some(end) = rest.find('"') else { continue };
                let key = &rest[..end];
                if !key.is_empty()
                    && key
                        .bytes()
                        .all(|c| c.is_ascii_lowercase() || c == b'_' || c.is_ascii_digit())
                {
                    read.insert(key.to_owned());
                }
            }
        }
        assert!(
            read.len() >= 30,
            "the scan found {} keys: {read:?}",
            read.len()
        );
        let missing: Vec<&String> = read
            .iter()
            .filter(|k| !is_known(k) && !["content", "tokens"].contains(&k.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "read by api.rs, not in KNOWN: {missing:?}"
        );
    }
}
