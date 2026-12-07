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
//! carries a fixed list of keys, so none of these fields can arrive there. A field no list names is
//! still ignored, a misspelled one included (`docs/serving.md` section 2).

use std::fmt;

use serde_json::{Map, Value};

use crate::engine::SamplingParams;

/// A 400 for one field: `param` is the field, `message` says why it is refused.
pub(crate) struct Refusal {
    pub(crate) param: &'static str,
    pub(crate) message: String,
}

/// What a neutral value may depend on, beyond the field's own value.
struct Context<'a> {
    /// The request's sampling, after its fields are read.
    sampling: &'a SamplingParams,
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
        holds: fn(&Value, &Context<'_>) -> bool,
    },
}

impl Neutral {
    fn holds(&self, v: &Value, c: &Context<'_>) -> bool {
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

/// `penalize_nl`: `true` is what the penalties do here (the newline is penalized like every other
/// token); `false` asks for the newline to be left out of them, which changes a logit only while
/// a penalty is on.
fn newline_is_penalized_anyway(v: &Value, c: &Context<'_>) -> bool {
    match v.as_bool() {
        Some(asked) => asked || !c.sampling.penalizes(),
        None => false,
    }
}

/// `id_slot`: -1 is any slot. 0 is the one slot of a server that runs one, which is where the
/// request runs.
fn slot_is_the_only_one(v: &Value, c: &Context<'_>) -> bool {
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
        why: "tail-free sampling is not in the sampler chain",
        neutral: Neutral::AtLeast(1.0),
    },
    Field {
        name: "penalize_nl",
        why: "the newline is penalized like every other token",
        neutral: Neutral::When {
            text: "true, or false while no penalty is on",
            holds: newline_is_penalized_anyway,
        },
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
/// refusal naming it. `sampling` is the request's, read; `slots` is the server's `--parallel`.
pub(crate) fn refuse(
    o: &Map<String, Value>,
    sampling: &SamplingParams,
    slots: usize,
) -> Result<(), Refusal> {
    let context = Context { sampling, slots };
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

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{Neutral, TABLE, refuse};
    use crate::engine::SamplingParams;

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
            ("penalize_nl", json!(false)),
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
            ("penalize_nl", json!(true)),
            ("penalize_nl", json!(false)),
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

    /// The sampling a request that sets no penalty has.
    fn plain() -> SamplingParams {
        SamplingParams::default()
    }

    /// The same with a repeat penalty on.
    fn penalizing() -> SamplingParams {
        SamplingParams {
            repeat_penalty: 1.1,
            ..plain()
        }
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
            // `id_slot` 1 is no slot of a server of one; `penalize_nl` false asks for the
            // newline's exemption only while a penalty is on.
            let r = refuse(&body(field, v), &penalizing(), 1)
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
                refuse(&body(field, v), &plain(), 1).is_ok(),
                "{field} {v} was refused"
            );
        }
        for f in TABLE {
            assert!(
                refuse(&body(f.name, &Value::Null), &penalizing(), 4).is_ok(),
                "{} null was refused",
                f.name
            );
        }
        assert!(refuse(&serde_json::Map::new(), &plain(), 1).is_ok());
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
            ("penalize_nl", json!(0)),
            ("id_slot", json!("0")),
        ] {
            assert!(
                refuse(&body(field, &v), &plain(), 1).is_err(),
                "{field} {v} passed"
            );
        }
    }

    #[test]
    fn the_numbers_cut_where_the_table_says() {
        let edge = |field: &str, v: Value| refuse(&body(field, &v), &plain(), 1).is_ok();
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
    fn penalize_nl_false_is_refused_only_while_a_penalty_is_on() {
        let off = json!({"penalize_nl": false});
        let on = json!({"penalize_nl": true});
        let (off, on) = (
            off.as_object().expect("an object"),
            on.as_object().expect("an object"),
        );
        assert!(refuse(off, &plain(), 1).is_ok());
        assert_eq!(
            refuse(off, &penalizing(), 1).err().map(|r| r.param),
            Some("penalize_nl")
        );
        // `true` is what the penalties do here, with or without one.
        assert!(refuse(on, &plain(), 1).is_ok());
        assert!(refuse(on, &penalizing(), 1).is_ok());
        // A window of 0 turns the penalties off whatever their values.
        let windowless = SamplingParams {
            repeat_last_n: 0,
            ..penalizing()
        };
        assert!(refuse(off, &windowless, 1).is_ok());
    }

    #[test]
    fn id_slot_zero_is_a_slot_only_on_a_server_of_one() {
        let zero = json!({"id_slot": 0});
        let zero = zero.as_object().expect("an object");
        assert!(refuse(zero, &plain(), 1).is_ok());
        assert_eq!(
            refuse(zero, &plain(), 2).err().map(|r| r.param),
            Some("id_slot")
        );
        let any = json!({"id_slot": -1});
        assert!(refuse(any.as_object().expect("an object"), &plain(), 4).is_ok());
        let other = json!({"id_slot": 1});
        assert!(refuse(other.as_object().expect("an object"), &plain(), 1).is_err());
    }

    #[test]
    fn a_misspelled_or_unknown_field_is_not_the_tables_business() {
        for k in ["temprature", "n_kep", "lora_adapters", "tfs", "slot_id"] {
            assert!(
                refuse(&body(k, &json!(5)), &plain(), 1).is_ok(),
                "{k} was refused"
            );
        }
    }

    #[test]
    fn the_first_field_in_the_table_is_the_one_named() {
        let mut o = serde_json::Map::new();
        o.insert("lora".into(), json!([1]));
        o.insert("n_cmpl".into(), json!(3));
        assert_eq!(
            refuse(&o, &plain(), 1).err().map(|r| r.param),
            Some("n_cmpl")
        );
    }

    #[test]
    fn a_neutral_value_prints_as_the_values_it_stands_for() {
        assert_eq!(Neutral::Is(&[0.0, 1.0]).to_string(), "0 or 1");
        assert_eq!(Neutral::AtLeast(1.0).to_string(), "1 or more");
        assert_eq!(Neutral::Below(0.0).to_string(), "below 0");
        assert_eq!(Neutral::Empty.to_string(), "[]");
    }
}
