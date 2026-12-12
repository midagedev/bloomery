//! The server's sampling defaults: the values a request that sets none of a field is sampled with.
//!
//! One resolution, once, at the bind: a built-in value (llama-server's, [`SamplingParams`]) or a
//! model file's `general.sampling.*` key ([`gguf::sampling`]), the file before the built-in value, as
//! llama.cpp's `common_init_sampler_from_model` takes the file's keys over its built-in ones. A
//! request field wins over both (request, then file, then built-in); the server takes no sampling
//! flag, so there is no layer between. A request that starts its program at once keeps its
//! temperature of 0, and a request whose temperature is 0 is sampled from the built-in values, not
//! the file's ([`crate::api`]'s `gen_params`). The load prints each default with where it came
//! from ([`SamplingDefaults::line`]); `/props` shows the values and their sources.

use std::fmt;
use std::path::Path;

use gguf::LoadError;
use gguf::sampling::{self as keys, General};
use sampler::{Extras, Mirostat, Stage};
use serde_json::{Value, json};

use crate::engine::SamplingParams;

/// Where a default came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// llama-server's own value ([`SamplingParams::default`]).
    BuiltIn,
    /// The model file's `general.sampling.*` key.
    File,
}

impl Source {
    /// The word the load line and `/props` use.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Source::BuiltIn => "built-in",
            Source::File => "file",
        }
    }
}

/// One default as the load line and `/props` state it.
#[derive(Clone, Debug, PartialEq)]
struct Knob {
    /// The request field's name, which is also the field of `generation_settings`.
    name: &'static str,
    /// The model file's key for it.
    key: &'static str,
    value: Value,
    source: Source,
}

/// What a request that sets no field is sampled with, resolved once.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingDefaults {
    params: SamplingParams,
    /// What a request at a temperature of 0 starts from when the file's keys would make it a
    /// sampled request ([`SamplingDefaults::params_for`]); `None` when they would not.
    greedy: Option<SamplingParams>,
    knobs: Vec<Knob>,
}

/// A default the file names that the server cannot take, with the key and the layer it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused(String);

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// `file`'s value, else `built_in`, with the layer that gave it.
fn pick<T>(file: Option<T>, built_in: T) -> (T, Source) {
    match file {
        Some(v) => (v, Source::File),
        None => (built_in, Source::BuiltIn),
    }
}

impl SamplingDefaults {
    /// llama-server's own defaults, every one of them [`Source::BuiltIn`]: what a model file that
    /// names no sampling key resolves to.
    #[must_use]
    pub fn built_in() -> SamplingDefaults {
        SamplingDefaults::resolve(&General::default())
            .expect("the built-in defaults hold their own rules")
    }

    /// The defaults `file` names over the built-in values.
    ///
    /// # Errors
    ///
    /// [`Refused`], naming the key and the layer, for a value a request of the same field would
    /// be refused with: a repeat penalty that is not above 0, a repeat window below 0 (llama.cpp's
    /// -1, the whole context, is not taken), an XTC value outside 0..=1, a mirostat other than
    /// 0, 1 and 2, and a `sequence` that names a sampler this server does not have or none.
    pub fn resolve(file: &General) -> Result<SamplingDefaults, Refused> {
        let built = SamplingParams::default();
        let bx = Extras::default();
        let mut p = built.clone();
        let mut knobs: Vec<Knob> = Vec::with_capacity(12);
        let mut set = |name, key, value: Value, source| {
            knobs.push(Knob {
                name,
                key,
                value,
                source,
            });
        };
        let refuse = |key: &str, source: Source, why: String| {
            Refused(format!("{key} ({}): {why}", source.word()))
        };

        let (v, s) = pick(file.temp, built.temperature);
        p.temperature = v;
        set("temperature", keys::TEMP, json!(f64::from(v)), s);

        let (v, s) = pick(file.top_k, built.top_k);
        p.top_k = v;
        set("top_k", keys::TOP_K, json!(v), s);

        let (v, s) = pick(file.top_p, built.top_p);
        p.top_p = v;
        set("top_p", keys::TOP_P, json!(f64::from(v)), s);

        let (v, s) = pick(file.min_p, built.min_p);
        p.min_p = v;
        set("min_p", keys::MIN_P, json!(f64::from(v)), s);

        let (v, s) = pick(file.penalty_repeat, built.repeat_penalty);
        if !(v.is_finite() && v > 0.0 && (1.0 / v).is_finite()) {
            return Err(refuse(
                keys::PENALTY_REPEAT,
                s,
                format!("{v} is not a finite number above 0 with a finite reciprocal"),
            ));
        }
        p.repeat_penalty = v;
        set(
            "repeat_penalty",
            keys::PENALTY_REPEAT,
            json!(f64::from(v)),
            s,
        );

        let window = i32::try_from(built.repeat_last_n).unwrap_or(i32::MAX);
        let (v, s) = pick(file.penalty_last_n, window);
        // llama.cpp reads -1 as the whole context: no context is longer than `i32::MAX`
        // ids, so that is a window over every id; any other negative is no window.
        p.repeat_last_n = if v == -1 {
            usize::try_from(i32::MAX).unwrap_or(usize::MAX)
        } else {
            usize::try_from(v).map_err(|_| {
                refuse(
                    keys::PENALTY_LAST_N,
                    s,
                    format!("{v} is below -1: 0 is no penalty window, -1 the whole context"),
                )
            })?
        };
        set("repeat_last_n", keys::PENALTY_LAST_N, json!(v), s);

        let unit = |key, v: f32, s| {
            if (0.0..=1.0).contains(&v) {
                Ok(v)
            } else {
                Err(refuse(key, s, format!("{v} is outside 0..=1")))
            }
        };
        let (v, s) = pick(file.xtc_probability, bx.xtc_probability);
        p.extras.xtc_probability = unit(keys::XTC_PROBABILITY, v, s)?;
        set(
            "xtc_probability",
            keys::XTC_PROBABILITY,
            json!(f64::from(v)),
            s,
        );

        let (v, s) = pick(file.xtc_threshold, bx.xtc_threshold);
        p.extras.xtc_threshold = unit(keys::XTC_THRESHOLD, v, s)?;
        set("xtc_threshold", keys::XTC_THRESHOLD, json!(f64::from(v)), s);

        let (v, s) = pick(file.mirostat, 0);
        p.extras.mirostat = match v {
            0 => Mirostat::Off,
            1 => Mirostat::V1,
            2 => Mirostat::V2,
            other => {
                return Err(refuse(
                    keys::MIROSTAT,
                    s,
                    format!("{other} is none of 0 (off), 1 and 2"),
                ));
            }
        };
        set("mirostat", keys::MIROSTAT, json!(v), s);

        let (v, s) = pick(file.mirostat_tau, bx.mirostat_tau);
        p.extras.mirostat_tau = v;
        set("mirostat_tau", keys::MIROSTAT_TAU, json!(f64::from(v)), s);

        let (v, s) = pick(file.mirostat_eta, bx.mirostat_eta);
        p.extras.mirostat_eta = v;
        set("mirostat_eta", keys::MIROSTAT_ETA, json!(f64::from(v)), s);

        let (order, s) = pick(file.sequence.as_deref(), "");
        if s != Source::BuiltIn {
            p.extras.order =
                sequence_stages(order).map_err(|why| refuse(keys::SEQUENCE, s, why))?;
        }
        let names: Vec<&str> = match &p.extras.order {
            Some(stages) => stages.iter().map(|st| st.name()).collect(),
            None => Stage::DEFAULT_ORDER.iter().map(|st| st.name()).collect(),
        };
        set("samplers", keys::SEQUENCE, json!(names), s);

        // The keys that read the ids before a draw or move the best candidate at a temperature of
        // 0 (the penalties' window, XTC, a chain order without `temperature`) turn a greedy request
        // into a sampled one: a request of temperature 0 starts from the built-in values of them.
        let greedy = (p.repeat_penalty != built.repeat_penalty
            || p.repeat_last_n != built.repeat_last_n
            || p.extras != built.extras)
            .then(|| SamplingParams {
                repeat_penalty: built.repeat_penalty,
                repeat_last_n: built.repeat_last_n,
                extras: built.extras.clone(),
                ..p.clone()
            });
        Ok(SamplingDefaults {
            params: p,
            greedy,
            knobs,
        })
    }

    /// The defaults the model file at `path` names, over the built-in ones.
    /// A path that is no GGUF file (a folder, a checkpoint's file of another format) names none.
    ///
    /// # Errors
    ///
    /// [`Refused`] naming the file, for a GGUF file whose header cannot be read or whose
    /// `general.sampling.*` key holds a value of another type, or one the server cannot take
    /// ([`SamplingDefaults::resolve`]).
    pub fn of_model_file(path: &Path) -> Result<SamplingDefaults, Refused> {
        let named = |why: &dyn fmt::Display| Refused(format!("{}: {why}", path.display()));
        let file = if path.is_file() {
            match gguf::inventory_of(path) {
                Ok(header) => General::read_with(|key| header.value(key)).map_err(|e| named(&e))?,
                Err(LoadError::BadMagic(_)) => General::default(),
                Err(e) => return Err(named(&e)),
            }
        } else {
            General::default()
        };
        SamplingDefaults::resolve(&file).map_err(|e| named(&e))
    }

    /// The defaults as the request parser starts from them: the five sampler fields, the repeat
    /// window, XTC, mirostat and the chain's order.
    #[must_use]
    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// The defaults a request of `temperature` starts from. A request of temperature 0 (or
    /// below) is greedy, the engine's argmax, and stays greedy whatever the file names: it does
    /// not take the file's repeat penalty and window, XTC, mirostat or chain order (any of which
    /// would make it a sampler's draw and take it off the jump arm of a constrained call), but
    /// llama-server's own built-in values of them; the file's other keys, which do not move the
    /// argmax, stay. A request that sets one of those fields itself still gets it, and a request
    /// above 0 starts from the file's whole set ([`SamplingDefaults::params`]).
    #[must_use]
    pub fn params_for(&self, temperature: f32) -> &SamplingParams {
        match &self.greedy {
            Some(greedy) if temperature <= 0.0 => greedy,
            _ => &self.params,
        }
    }

    /// Whether any default is not the built-in one.
    #[must_use]
    pub fn is_set(&self) -> bool {
        self.knobs.iter().any(|k| k.source != Source::BuiltIn)
    }

    /// The load's one line: each default with its value and where it came from, the key of the
    /// model file's it came from named for a default the file gave.
    #[must_use]
    pub fn line(&self) -> String {
        let each: Vec<String> = self
            .knobs
            .iter()
            .map(|k| {
                let value = match &k.value {
                    Value::Array(names) => names
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(","),
                    // A float is the f32's own digits, not its widening's.
                    v if v.is_f64() => f32_text(v.as_f64().unwrap_or(0.0)),
                    v => v.to_string(),
                };
                match k.source {
                    Source::File => format!("{}={value} (file: {})", k.name, k.key),
                    other => format!("{}={value} ({})", k.name, other.word()),
                }
            })
            .collect();
        format!("sampling defaults: {}", each.join(", "))
    }

    /// `/props`' `sampling_defaults`: each default's value and where it came from.
    #[must_use]
    pub fn props(&self) -> Value {
        let mut o = serde_json::Map::new();
        for k in &self.knobs {
            o.insert(
                k.name.to_owned(),
                json!({"value": k.value, "from": k.source.word(), "key": k.key}),
            );
        }
        Value::Object(o)
    }
}

/// An f32 value that was widened to `x`, in the digits of the f32.
fn f32_text(x: f64) -> String {
    format!("{}", x as f32)
}

/// The chain `general.sampling.sequence` names: `;`-separated sampler names, read as a request's
/// `samplers` is (llama.cpp splits the text on `;`, `common_init_sampler_from_model`), by the same
/// rules, so a name the server lacks is refused where llama.cpp skips it.
fn sequence_stages(text: &str) -> Result<Option<Vec<Stage>>, String> {
    let names: Vec<&str> = text
        .split(';')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .collect();
    if names.is_empty() {
        return Err("names no sampler".to_owned());
    }
    crate::api::sampler_stages(&names)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The keys a Qwen file carries, as its header holds them.
    fn qwen() -> General {
        General {
            temp: Some(1.0),
            top_k: Some(20),
            top_p: Some(0.95),
            ..General::default()
        }
    }

    fn knob<'a>(d: &'a SamplingDefaults, name: &str) -> &'a Knob {
        d.knobs.iter().find(|k| k.name == name).expect("a knob")
    }

    /// A file that names no key leaves every default at llama-server's own, each from `built-in`.
    #[test]
    fn a_file_with_no_sampling_key_leaves_the_built_in_defaults() {
        let d = SamplingDefaults::resolve(&General::default()).unwrap();
        assert_eq!(*d.params(), SamplingParams::default());
        assert!(!d.is_set());
        assert!(d.knobs.iter().all(|k| k.source == Source::BuiltIn));
        assert_eq!(d, SamplingDefaults::built_in());
        assert!(
            d.line().contains("temperature=0.8 (built-in)"),
            "{}",
            d.line()
        );
    }

    /// The keys a file names set the defaults and no others; the line and `/props` say which
    /// came from the file, and the others stay built-in.
    #[test]
    fn the_keys_a_file_names_set_the_defaults_it_names() {
        let d = SamplingDefaults::resolve(&qwen()).unwrap();
        let p = d.params();
        assert_eq!(
            (p.temperature, p.top_k, p.top_p, p.min_p),
            (1.0, 20, 0.95, 0.05)
        );
        assert_eq!(p.repeat_penalty, 1.0);
        assert_eq!(p.repeat_last_n, 64);
        assert_eq!(p.extras, Extras::default());
        assert!(d.is_set());
        let line = d.line();
        for part in [
            "temperature=1 (file: general.sampling.temp)",
            "top_k=20 (file: general.sampling.top_k)",
            "top_p=0.95 (file: general.sampling.top_p)",
            "min_p=0.05 (built-in)",
            "repeat_penalty=1 (built-in)",
            "repeat_last_n=64 (built-in)",
            "mirostat=0 (built-in)",
            "samplers=penalties,dry,top_n_sigma,top_k,typ_p,top_p,min_p,xtc,temperature (built-in)",
        ] {
            assert!(line.contains(part), "{part:?} in {line}");
        }
        assert!(!line.contains('\n'), "one line: {line}");
        let props = d.props();
        assert_eq!(props["temperature"]["from"], "file");
        assert_eq!(props["temperature"]["value"], 1.0);
        assert_eq!(props["top_k"]["value"], 20);
        assert_eq!(props["min_p"]["from"], "built-in");
        assert_eq!(props["top_p"]["key"], "general.sampling.top_p");
    }

    /// The file wins over the built-in value, knob by knob, and a knob the file leaves out stays
    /// built-in; the load line names only those two layers (the server takes no sampling flag,
    /// and the type has no third source). Mutant: `pick` answering the built-in value over the
    /// file's goes red on the first assertion.
    #[test]
    fn the_file_wins_over_the_built_in_value_knob_by_knob() {
        let d = SamplingDefaults::resolve(&qwen()).unwrap();
        let p = d.params();
        assert_eq!((p.temperature, p.top_k, p.top_p), (1.0, 20, 0.95));
        assert_eq!(p.min_p, SamplingParams::default().min_p);
        assert_eq!(knob(&d, "temperature").source, Source::File);
        assert_eq!(knob(&d, "top_k").source, Source::File);
        assert_eq!(knob(&d, "min_p").source, Source::BuiltIn);
        assert_eq!(knob(&d, "repeat_penalty").source, Source::BuiltIn);
        assert!(!d.line().contains("(flag)"), "{}", d.line());
    }

    /// `general.sampling.penalty_last_n` -1 is llama.cpp's whole context: a window over every id,
    /// where the file still says -1; 0 is no window and below -1 is refused by key. Mutant: the -1
    /// arm removed (the file is refused at load).
    #[test]
    fn a_penalty_window_of_minus_one_is_the_whole_context() {
        let file = |n| General {
            penalty_last_n: Some(n),
            ..General::default()
        };
        let d = SamplingDefaults::resolve(&file(-1)).unwrap();
        assert_eq!(d.params().repeat_last_n, i32::MAX as usize);
        assert!(d.line().contains("repeat_last_n=-1 (file:"), "{}", d.line());
        let d = SamplingDefaults::resolve(&file(0)).unwrap();
        assert_eq!(d.params().repeat_last_n, 0);
        let e = SamplingDefaults::resolve(&file(-2)).unwrap_err();
        assert!(e.to_string().contains("penalty_last_n"), "{e}");
    }

    /// The whole family resolves into the fields the request parser starts from, and a sequence
    /// becomes the chain's order.
    #[test]
    fn the_whole_family_reaches_the_request_defaults() {
        let file = General {
            sequence: Some("top_k;top_p;temperature".into()),
            penalty_last_n: Some(32),
            penalty_repeat: Some(1.1),
            xtc_probability: Some(0.5),
            xtc_threshold: Some(0.2),
            mirostat: Some(2),
            mirostat_tau: Some(4.0),
            mirostat_eta: Some(0.2),
            ..General::default()
        };
        let d = SamplingDefaults::resolve(&file).unwrap();
        let p = d.params();
        assert_eq!((p.repeat_last_n, p.repeat_penalty), (32, 1.1));
        let x = &p.extras;
        assert_eq!((x.xtc_probability, x.xtc_threshold), (0.5, 0.2));
        assert_eq!(
            (x.mirostat, x.mirostat_tau, x.mirostat_eta),
            (Mirostat::V2, 4.0, 0.2)
        );
        assert_eq!(
            x.order,
            Some(vec![Stage::TopK, Stage::TopP, Stage::Temperature])
        );
        assert!(
            d.line()
                .contains("samplers=top_k,top_p,temperature (file: general.sampling.sequence)"),
            "{}",
            d.line()
        );
    }

    /// A value a request of the field would be refused with is refused at the load, naming the key
    /// and the layer it came from (the file).
    #[test]
    fn a_value_the_server_cannot_take_is_refused_by_key_and_layer() {
        for (file, key) in [
            (
                General {
                    penalty_repeat: Some(0.0),
                    ..General::default()
                },
                keys::PENALTY_REPEAT,
            ),
            (
                General {
                    penalty_repeat: Some(-1.0),
                    ..General::default()
                },
                keys::PENALTY_REPEAT,
            ),
            (
                General {
                    penalty_last_n: Some(-2),
                    ..General::default()
                },
                keys::PENALTY_LAST_N,
            ),
            (
                General {
                    xtc_probability: Some(1.5),
                    ..General::default()
                },
                keys::XTC_PROBABILITY,
            ),
            (
                General {
                    xtc_threshold: Some(-0.1),
                    ..General::default()
                },
                keys::XTC_THRESHOLD,
            ),
            (
                General {
                    mirostat: Some(3),
                    ..General::default()
                },
                keys::MIROSTAT,
            ),
            (
                General {
                    sequence: Some("top_k;bogus".into()),
                    ..General::default()
                },
                keys::SEQUENCE,
            ),
            (
                General {
                    sequence: Some("infill".into()),
                    ..General::default()
                },
                keys::SEQUENCE,
            ),
            (
                General {
                    sequence: Some(" ; ;".into()),
                    ..General::default()
                },
                keys::SEQUENCE,
            ),
        ] {
            let e = SamplingDefaults::resolve(&file).unwrap_err();
            assert!(
                e.to_string().starts_with(&format!("{key} (file): ")),
                "{file:?}: {e}"
            );
        }
    }

    /// A temporary GGUF header: `kvs` and no tensor.
    fn header_file(name: &str, kvs: &[(&str, gguf::Value)]) -> std::path::PathBuf {
        let kvs: Vec<_> = kvs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        let layout = gguf::write::Layout::new(&kvs, Vec::new()).expect("a layout");
        let path =
            std::env::temp_dir().join(format!("serve-defaults-{}-{name}.gguf", std::process::id()));
        std::fs::write(&path, layout.header_bytes()).expect("a header");
        path
    }

    /// The model file's header is read once at the bind: its keys become the defaults, a file with
    /// none the built-in ones, a path that is no GGUF none, and a key of the wrong type is a named
    /// load error with the file.
    #[test]
    fn a_model_files_header_is_read_into_the_defaults() {
        use gguf::Value as V;
        let with = header_file(
            "with",
            &[
                ("general.architecture", V::String("qwen3moe".into())),
                (keys::TOP_K, V::U32(20)),
                (keys::TOP_P, V::F32(0.95)),
                (keys::TEMP, V::F32(1.0)),
            ],
        );
        let d = SamplingDefaults::of_model_file(&with).unwrap();
        assert_eq!(d, SamplingDefaults::resolve(&qwen()).unwrap());
        let _ = std::fs::remove_file(&with);

        let none = header_file(
            "none",
            &[("general.architecture", V::String("qwen3moe".into()))],
        );
        assert_eq!(
            SamplingDefaults::of_model_file(&none).unwrap(),
            SamplingDefaults::built_in()
        );
        let _ = std::fs::remove_file(&none);

        let wrong = header_file("wrong", &[(keys::TEMP, V::String("0.7".into()))]);
        let e = SamplingDefaults::of_model_file(&wrong)
            .unwrap_err()
            .to_string();
        assert!(e.contains(&wrong.display().to_string()), "{e}");
        assert!(
            e.contains("general.sampling.temp: a string (\"0.7\"), not a finite number"),
            "{e}"
        );
        let _ = std::fs::remove_file(&wrong);

        let not_gguf =
            std::env::temp_dir().join(format!("serve-defaults-{}-text", std::process::id()));
        std::fs::write(&not_gguf, b"not a gguf file").unwrap();
        assert_eq!(
            SamplingDefaults::of_model_file(&not_gguf).unwrap(),
            SamplingDefaults::built_in()
        );
        let _ = std::fs::remove_file(&not_gguf);
        assert_eq!(
            SamplingDefaults::of_model_file(&std::env::temp_dir()).unwrap(),
            SamplingDefaults::built_in()
        );
    }
}
