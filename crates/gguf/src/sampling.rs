//! The sampling defaults a model file names: its `general.sampling.*` keys.
//!
//! The key names and their order are llama.cpp's (`LLM_KV_GENERAL_SAMPLING_*`,
//! `src/llama-arch.cpp` lines 204-215; `common_init_sampler_from_model`,
//! `common/common.cpp` lines 1079-1137, which takes each present key as the
//! server's default unless the command line set it). A key the file lacks is
//! `None` here, so a caller's own default stands. A key of a type that is no
//! number (or no string, for the sequence) is refused by name: llama.cpp reads
//! a key's text through `strtol` or `strtof` and leaves the default where the
//! text is no number, which hides a file's mistake; this reader does not.

use std::fmt;

use crate::{Gguf, Value};

pub const SEQUENCE: &str = "general.sampling.sequence";
pub const TOP_K: &str = "general.sampling.top_k";
pub const TOP_P: &str = "general.sampling.top_p";
pub const MIN_P: &str = "general.sampling.min_p";
pub const XTC_PROBABILITY: &str = "general.sampling.xtc_probability";
pub const XTC_THRESHOLD: &str = "general.sampling.xtc_threshold";
pub const TEMP: &str = "general.sampling.temp";
pub const PENALTY_LAST_N: &str = "general.sampling.penalty_last_n";
pub const PENALTY_REPEAT: &str = "general.sampling.penalty_repeat";
pub const MIROSTAT: &str = "general.sampling.mirostat";
pub const MIROSTAT_TAU: &str = "general.sampling.mirostat_tau";
pub const MIROSTAT_ETA: &str = "general.sampling.mirostat_eta";

/// The sampling knobs a file or a command line sets, each as the file or line
/// gave it; `None` is a knob it leaves alone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct General {
    /// The sampler chain's order, `;`-separated sampler names
    /// (`general.sampling.sequence`); `None` also for an empty text.
    pub sequence: Option<String>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub xtc_probability: Option<f32>,
    pub xtc_threshold: Option<f32>,
    pub temp: Option<f32>,
    pub penalty_last_n: Option<i32>,
    pub penalty_repeat: Option<f32>,
    pub mirostat: Option<i32>,
    pub mirostat_tau: Option<f32>,
    pub mirostat_eta: Option<f32>,
}

/// A `general.sampling.*` key whose value is of a type or a size the key does
/// not take.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrongType {
    pub key: &'static str,
    /// What the file holds: its type and, for a scalar, its value.
    pub found: String,
    /// What the key takes.
    pub wanted: &'static str,
}

impl fmt::Display for WrongType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}, not {}", self.key, self.found, self.wanted)
    }
}

impl std::error::Error for WrongType {}

impl General {
    /// The knobs `header` names.
    ///
    /// # Errors
    ///
    /// [`WrongType`] for the first key whose value the key does not take.
    pub fn read(header: &Gguf) -> Result<General, WrongType> {
        General::read_with(|key| header.value(key))
    }

    /// The knobs `lookup` names, a key's value by its full name.
    ///
    /// # Errors
    ///
    /// [`WrongType`] for the first key whose value the key does not take.
    pub fn read_with<'a>(lookup: impl Fn(&str) -> Option<&'a Value>) -> Result<General, WrongType> {
        let int = |key| lookup(key).map(|v| int_of(key, v)).transpose();
        let float = |key| lookup(key).map(|v| float_of(key, v)).transpose();
        let sequence = match lookup(SEQUENCE) {
            None => None,
            Some(Value::String(s)) if s.trim().is_empty() => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(other) => {
                return Err(WrongType {
                    key: SEQUENCE,
                    found: describe(other),
                    wanted: "a string of sampler names",
                });
            }
        };
        Ok(General {
            sequence,
            top_k: int(TOP_K)?,
            top_p: float(TOP_P)?,
            min_p: float(MIN_P)?,
            xtc_probability: float(XTC_PROBABILITY)?,
            xtc_threshold: float(XTC_THRESHOLD)?,
            temp: float(TEMP)?,
            penalty_last_n: int(PENALTY_LAST_N)?,
            penalty_repeat: float(PENALTY_REPEAT)?,
            mirostat: int(MIROSTAT)?,
            mirostat_tau: float(MIROSTAT_TAU)?,
            mirostat_eta: float(MIROSTAT_ETA)?,
        })
    }

    /// Whether the file or line named no knob.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == General::default()
    }
}

/// `v` as the i32 `key` takes: any integer type whose value fits.
fn int_of(key: &'static str, v: &Value) -> Result<i32, WrongType> {
    let n = match *v {
        Value::U8(n) => Some(i64::from(n)),
        Value::I8(n) => Some(i64::from(n)),
        Value::U16(n) => Some(i64::from(n)),
        Value::I16(n) => Some(i64::from(n)),
        Value::U32(n) => Some(i64::from(n)),
        Value::I32(n) => Some(i64::from(n)),
        Value::I64(n) => Some(n),
        Value::U64(n) => i64::try_from(n).ok(),
        _ => None,
    };
    n.and_then(|n| i32::try_from(n).ok()).ok_or(WrongType {
        key,
        found: describe(v),
        wanted: "an integer that fits 32 bits",
    })
}

/// `v` as the finite f32 `key` takes: a float type, or an integer type.
fn float_of(key: &'static str, v: &Value) -> Result<f32, WrongType> {
    let x = match *v {
        Value::F32(x) => Some(x),
        Value::F64(x) => Some(x as f32),
        Value::U8(n) => Some(f32::from(n)),
        Value::I8(n) => Some(f32::from(n)),
        Value::U16(n) => Some(f32::from(n)),
        Value::I16(n) => Some(f32::from(n)),
        Value::U32(n) => Some(n as f32),
        Value::I32(n) => Some(n as f32),
        Value::U64(n) => Some(n as f32),
        Value::I64(n) => Some(n as f32),
        _ => None,
    };
    x.filter(|x| x.is_finite()).ok_or(WrongType {
        key,
        found: describe(v),
        wanted: "a finite number",
    })
}

/// A value's type and, for a scalar, the value, as a refusal names it.
fn describe(v: &Value) -> String {
    match v {
        Value::U8(n) => format!("a u8 ({n})"),
        Value::I8(n) => format!("an i8 ({n})"),
        Value::U16(n) => format!("a u16 ({n})"),
        Value::I16(n) => format!("an i16 ({n})"),
        Value::U32(n) => format!("a u32 ({n})"),
        Value::I32(n) => format!("an i32 ({n})"),
        Value::F32(n) => format!("an f32 ({n})"),
        Value::Bool(b) => format!("a bool ({b})"),
        Value::String(s) => format!("a string ({s:?})"),
        Value::Array(a) => format!("an array of {} values", a.len()),
        Value::U64(n) => format!("a u64 ({n})"),
        Value::I64(n) => format!("an i64 ({n})"),
        Value::F64(n) => format!("an f64 ({n})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(pairs: &[(&str, Value)]) -> Result<General, WrongType> {
        General::read_with(|key| pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v))
    }

    /// A file with no sampling key names nothing, and the keys a Qwen file carries (an f32
    /// temperature, a u32 top-k, an f32 top-p) come back as they are stored.
    #[test]
    fn a_file_names_the_knobs_it_carries_and_no_others() {
        assert!(read(&[]).unwrap().is_empty());
        let g = read(&[
            (TOP_K, Value::U32(20)),
            (TOP_P, Value::F32(0.95)),
            (TEMP, Value::F32(1.0)),
        ])
        .unwrap();
        assert_eq!(
            g,
            General {
                top_k: Some(20),
                top_p: Some(0.95),
                temp: Some(1.0),
                ..General::default()
            }
        );
        assert!(!g.is_empty());
    }

    /// Every key of the family is read, an integer key from any integer type that fits and a
    /// float key from a float or an integer.
    #[test]
    fn every_key_of_the_family_is_read() {
        let g = read(&[
            (SEQUENCE, Value::String("top_k;top_p;temperature".into())),
            (TOP_K, Value::I64(40)),
            (TOP_P, Value::F64(0.9)),
            (MIN_P, Value::F32(0.05)),
            (XTC_PROBABILITY, Value::F32(0.5)),
            (XTC_THRESHOLD, Value::I32(0)),
            (TEMP, Value::U8(1)),
            (PENALTY_LAST_N, Value::I32(64)),
            (PENALTY_REPEAT, Value::F32(1.1)),
            (MIROSTAT, Value::U32(2)),
            (MIROSTAT_TAU, Value::F32(5.0)),
            (MIROSTAT_ETA, Value::F32(0.1)),
        ])
        .unwrap();
        assert_eq!(g.sequence.as_deref(), Some("top_k;top_p;temperature"));
        assert_eq!(g.top_k, Some(40));
        assert_eq!(g.top_p, Some(0.9));
        assert_eq!(g.min_p, Some(0.05));
        assert_eq!((g.xtc_probability, g.xtc_threshold), (Some(0.5), Some(0.0)));
        assert_eq!(g.temp, Some(1.0));
        assert_eq!((g.penalty_last_n, g.penalty_repeat), (Some(64), Some(1.1)));
        assert_eq!(
            (g.mirostat, g.mirostat_tau, g.mirostat_eta),
            (Some(2), Some(5.0), Some(0.1))
        );
    }

    /// A key of a type it does not take is refused by name with what the file holds: a string
    /// where a number goes, a float where an integer goes, a number past 32 bits, a value that
    /// is no number, and a number where the sequence's text goes.
    #[test]
    fn a_key_of_the_wrong_type_is_refused_by_name() {
        for (key, v, wanted) in [
            (TEMP, Value::String("0.7".into()), "a finite number"),
            (TEMP, Value::Bool(true), "a finite number"),
            (TEMP, Value::F32(f32::NAN), "a finite number"),
            (
                TOP_P,
                Value::Array(vec![Value::F32(0.9)]),
                "a finite number",
            ),
            (TOP_K, Value::F32(20.0), "an integer that fits 32 bits"),
            (TOP_K, Value::U64(u64::MAX), "an integer that fits 32 bits"),
            (TOP_K, Value::I64(1 << 40), "an integer that fits 32 bits"),
            (
                MIROSTAT,
                Value::String("2".into()),
                "an integer that fits 32 bits",
            ),
            (SEQUENCE, Value::U32(3), "a string of sampler names"),
        ] {
            let e = read(&[(key, v.clone())]).unwrap_err();
            assert_eq!(e.key, key, "{v:?}");
            assert_eq!(e.wanted, wanted, "{v:?}");
            let text = e.to_string();
            assert!(
                text.starts_with(key) && text.contains(&describe(&v)),
                "{text}"
            );
        }
        // the first wrong key is the one named, whatever the others hold
        let e = read(&[(TEMP, Value::Bool(false)), (TOP_K, Value::F32(1.5))]).unwrap_err();
        assert_eq!(e.key, TOP_K);
    }

    /// llama.cpp reads no sequence from an empty text, and neither does this reader.
    #[test]
    fn an_empty_sequence_names_no_sequence() {
        assert_eq!(
            read(&[(SEQUENCE, Value::String(String::new()))])
                .unwrap()
                .sequence,
            None
        );
        assert_eq!(
            read(&[(SEQUENCE, Value::String("  ".into()))])
                .unwrap()
                .sequence,
            None
        );
    }
}
