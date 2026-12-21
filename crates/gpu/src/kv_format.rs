//! The format a GQA load holds its K/V cache planes in, and the one rule that picks it.
//!
//! Every load whose attention keeps the GQA cache layout (`[n_kv][ctx][head]` a side, in `f16`,
//! `q8_0`, or Hadamard-rotated quantized formats `hq4_1`/`q4_1`, `hq4`/`q4_0`, `hq3`/`q3_0`, with
//! independent K and V via `--cache-type-k`/`-ctk` and `--cache-type-v`/`-ctv`) takes its format
//! from [`KvChoice::choose_pair`] (or single-flag [`KvChoice::choose`]): the CLI flags win over
//! `BLOOMERY_QWEN3_KV`, else `f16`.

use crate::GpuError;
use model::arch::kv_quant::{KvPair, KvSideFmt};
use std::fmt;

/// The format a Qwen GQA load holds its K and V cache planes in: wraps [`KvPair`] while keeping
/// [`KvQ8::F16`] and [`KvQ8::Q8`] as associated constants for backwards compatibility across gates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct KvQ8(pub KvPair);

impl KvQ8 {
    /// `[n_kv][ctx][head]` f16 on both K and V.
    pub const F16: KvQ8 = KvQ8(KvPair::F16);
    /// Block-32 symmetric Q8_0 on both K and V (the untouched fast Q8_0 kernel path).
    pub const Q8: KvQ8 = KvQ8(KvPair {
        k: KvSideFmt::Q8_0,
        v: KvSideFmt::Q8_0,
    });

    /// The cache format selected by a legacy q8_0 boolean.
    #[must_use]
    pub const fn of(q8: bool) -> KvQ8 {
        if q8 { KvQ8::Q8 } else { KvQ8::F16 }
    }

    /// Construct from a [`KvPair`].
    #[must_use]
    pub const fn from_pair(pair: KvPair) -> KvQ8 {
        KvQ8(pair)
    }

    /// Underlying `(K, V)` side formats.
    #[must_use]
    pub const fn pair(self) -> KvPair {
        self.0
    }

    /// Whether both K and V are lossless FP16.
    #[must_use]
    pub const fn is_f16(self) -> bool {
        self.0.is_f16()
    }

    /// Whether both K and V are unrotated `Q8_0` (the legacy fast Q8 path).
    #[must_use]
    pub const fn is_q8(self) -> bool {
        matches!(
            self.0,
            KvPair {
                k: KvSideFmt::Q8_0,
                v: KvSideFmt::Q8_0,
            }
        )
    }

    /// Parse a single format word (applied to both K and V).
    #[must_use]
    pub fn parse(word: &str) -> Option<KvQ8> {
        KvSideFmt::parse(word).map(|f| KvQ8(KvPair { k: f, v: f }))
    }

    /// Canonical format display string (single name when `k == v`, else `"k=<k>/v=<v>"`).
    #[must_use]
    pub fn label(self) -> String {
        self.0.to_string()
    }

    /// Static name for uniform formats (`f16`, `q8_0`, `hq4_1`, `hq4`, `hq3`), or `"mixed"` when
    /// `k != v`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match (self.0.k, self.0.v) {
            (KvSideFmt::F16, KvSideFmt::F16) => "f16",
            (KvSideFmt::Q8_0, KvSideFmt::Q8_0) => "q8_0",
            (KvSideFmt::Hq4_1, KvSideFmt::Hq4_1) => "hq4_1",
            (KvSideFmt::Hq4, KvSideFmt::Hq4) => "hq4",
            (KvSideFmt::Hq3, KvSideFmt::Hq3) => "hq3",
            _ => "mixed",
        }
    }
}

impl fmt::Display for KvQ8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// What chose a load's cache format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFrom {
    /// `--cache-type-k` / `--cache-type-v`'s word(s).
    Flag,
    /// `BLOOMERY_QWEN3_KV`'s word, the flags unset.
    Lever,
    /// Neither set: f16.
    Default,
}

impl KvFrom {
    /// The word a load's record prints.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            KvFrom::Flag => "flag",
            KvFrom::Lever => "lever",
            KvFrom::Default => "default",
        }
    }
}

/// A load's cache format and what chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvChoice {
    pub kv: KvQ8,
    pub from: KvFrom,
}

impl KvChoice {
    /// Resolve independent `--cache-type-k` (`flag_k`) and `--cache-type-v` (`flag_v`), falling
    /// back to `lever` (`BLOOMERY_QWEN3_KV`) when both flags are unset. Returns `None` when none
    /// are set. Any unknown format word is refused by name.
    pub fn asked_pair(
        flag_k: Option<&str>,
        flag_v: Option<&str>,
        lever: Option<&str>,
    ) -> Result<Option<KvChoice>, GpuError> {
        if flag_k.is_some() || flag_v.is_some() {
            let pair = KvPair::from_flags(flag_k, flag_v)
                .map_err(|detail| GpuError::shape("KvChoice::asked", detail))?;
            return Ok(Some(KvChoice {
                kv: KvQ8(pair),
                from: KvFrom::Flag,
            }));
        }
        let Some(word) = lever else {
            return Ok(None);
        };
        let pair = KvPair::from_flags(Some(word), None)
            .map_err(|detail| GpuError::shape("KvChoice::asked", detail))?;
        Ok(Some(KvChoice {
            kv: KvQ8(pair),
            from: KvFrom::Lever,
        }))
    }

    /// [`KvChoice::asked_pair`], defaulting to `f16` when unset.
    pub fn choose_pair(
        flag_k: Option<&str>,
        flag_v: Option<&str>,
        lever: Option<&str>,
    ) -> Result<KvChoice, GpuError> {
        Ok(
            KvChoice::asked_pair(flag_k, flag_v, lever)?.unwrap_or(KvChoice {
                kv: KvQ8::F16,
                from: KvFrom::Default,
            }),
        )
    }

    /// Single-flag form of [`KvChoice::asked_pair`].
    pub fn asked(flag: Option<&str>, lever: Option<&str>) -> Result<Option<KvChoice>, GpuError> {
        KvChoice::asked_pair(flag, None, lever)
    }

    /// Single-flag form of [`KvChoice::choose_pair`].
    pub fn choose(flag: Option<&str>, lever: Option<&str>) -> Result<KvChoice, GpuError> {
        KvChoice::choose_pair(flag, None, lever)
    }
}

#[cfg(test)]
mod tests {
    use super::{KvChoice, KvFrom, KvQ8};
    use crate::GpuError;
    use model::arch::kv_quant::{KvPair, KvSideFmt};

    #[test]
    fn the_cache_format_is_the_flags_then_the_levers_then_f16() {
        let choose = |flag, lever| KvChoice::choose(flag, lever).expect("a cache word");
        let set = |kv, from| KvChoice { kv, from };
        assert_eq!(choose(None, None), set(KvQ8::F16, KvFrom::Default));
        assert_eq!(KvChoice::asked(None, None).expect("unset"), None);
        assert_eq!(choose(Some("f16"), None), set(KvQ8::F16, KvFrom::Flag));
        assert_eq!(
            choose(Some("q8_0"), Some("f16")),
            set(KvQ8::Q8, KvFrom::Flag)
        );
        assert_eq!(choose(None, Some("q8_0")), set(KvQ8::Q8, KvFrom::Lever));
        assert_eq!(
            choose(Some("f16"), Some("fp8")),
            set(KvQ8::F16, KvFrom::Flag)
        );
        assert_eq!(
            KvChoice::choose_pair(Some("q8_0"), Some("hq4"), None).unwrap(),
            set(
                KvQ8::from_pair(KvPair {
                    k: KvSideFmt::Q8_0,
                    v: KvSideFmt::Hq4,
                }),
                KvFrom::Flag
            )
        );
        assert_eq!(
            choose(Some("q4_0"), None),
            set(
                KvQ8::from_pair(KvPair {
                    k: KvSideFmt::Hq4,
                    v: KvSideFmt::Hq4,
                }),
                KvFrom::Flag
            )
        );
        for (flag, lever) in [
            (Some("q8"), None),
            (None, Some("fp8")),
            (Some("q4"), Some("f16")),
            (Some(""), None),
        ] {
            let e: GpuError =
                KvChoice::choose(flag, lever).expect_err("a word the flag does not take");
            assert!(matches!(
                &e,
                GpuError::Shape {
                    what: "KvChoice::asked",
                    ..
                }
            ));
            assert!(e.to_string().contains("--cache-type-k takes"), "{e}");
        }
    }
}
