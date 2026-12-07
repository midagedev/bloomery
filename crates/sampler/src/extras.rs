//! The knobs of the samplers beyond [`SamplerParams`](crate::SamplerParams)'s five (typical-p,
//! mirostat, DRY, XTC, top-n-sigma, dynamic temperature), the newline exemption of the penalties,
//! and the order the chain runs in. Semantics are llama.cpp's (`src/llama-sampler.cpp`,
//! `common/sampling.cpp`, read at commit 610149b69 of 2026-12-07); each stage's formula is in
//! `chain.rs` and `dry.rs`, this file holds what the request says and what that makes of the chain.

use std::collections::HashMap;
use std::sync::Arc;

use crate::{ParamError, SamplerParams};

/// One sampler of llama-server's chain, by its `samplers` name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// The repetition, frequency and presence penalties (`penalties`).
    Penalties,
    /// DRY, the "don't repeat yourself" sequence penalty (`dry`).
    Dry,
    /// Cut at `max - n * sigma` of the logits (`top_n_sigma`).
    TopNSigma,
    /// The `k` best (`top_k`).
    TopK,
    /// Locally typical sampling (`typ_p`).
    TypicalP,
    /// The smallest best-first prefix of mass `p` (`top_p`).
    TopP,
    /// Drop what is below `p` times the best's probability (`min_p`).
    MinP,
    /// Exclude top choices (`xtc`).
    Xtc,
    /// Temperature, dynamic when `dynatemp_range` is set (`temperature`).
    Temperature,
}

impl Stage {
    /// llama-server's default order (`common_params_sampling::samplers`).
    pub const DEFAULT_ORDER: [Stage; 9] = [
        Stage::Penalties,
        Stage::Dry,
        Stage::TopNSigma,
        Stage::TopK,
        Stage::TypicalP,
        Stage::TopP,
        Stage::MinP,
        Stage::Xtc,
        Stage::Temperature,
    ];

    /// The name llama-server prints for the stage in `samplers`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Stage::Penalties => "penalties",
            Stage::Dry => "dry",
            Stage::TopNSigma => "top_n_sigma",
            Stage::TopK => "top_k",
            Stage::TypicalP => "typ_p",
            Stage::TopP => "top_p",
            Stage::MinP => "min_p",
            Stage::Xtc => "xtc",
            Stage::Temperature => "temperature",
        }
    }
}

/// Mirostat, llama-server's `mirostat` 0, 1 or 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mirostat {
    /// Not used; the chain of [`Stage`]s runs.
    #[default]
    Off,
    /// Mirostat 1: top-k from an estimate of Zipf's exponent.
    V1,
    /// Mirostat 2: drop what is more surprising than `mu`.
    V2,
}

/// DRY's sequence breakers as token ids: for each head token the tails that follow it, a breaker
/// that is one token having an empty tail. llama.cpp resolves its breaker strings against the
/// vocabulary (`get_overlapping_token_sequences`): every token whose text holds a breaker is a
/// one-token breaker, and every token whose text ends in the start of one is the head of a
/// breaker whose tail is the tokenization of what is left. The server does that resolution
/// (the sampler crate has no tokenizer) and passes the result here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Breakers {
    heads: HashMap<u32, Head>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Head {
    tails: Vec<Vec<u32>>,
    /// One of `tails` is empty: the head alone breaks a sequence.
    single: bool,
}

impl Breakers {
    /// No breaker.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Adds the breaker `head` followed by `tail` (empty for a one-token breaker); a tail already
    /// there for `head` is not added twice.
    pub fn add(&mut self, head: u32, tail: Vec<u32>) {
        let h = self.heads.entry(head).or_default();
        if !h.tails.contains(&tail) {
            h.single |= tail.is_empty();
            h.tails.push(tail);
        }
    }

    /// Whether no breaker is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heads.is_empty()
    }

    /// The tails that follow `head` in a breaker, none for a token that heads none.
    #[must_use]
    pub fn tails(&self, head: u32) -> &[Vec<u32>] {
        self.heads.get(&head).map_or(&[], |h| &h.tails)
    }

    /// Whether `token` alone is a breaker.
    #[must_use]
    pub fn is_single(&self, token: u32) -> bool {
        self.heads.get(&token).is_some_and(|h| h.single)
    }
}

/// DRY's parameters (`dry_multiplier` …).
#[derive(Debug, Clone, PartialEq)]
pub struct Dry {
    /// `dry_multiplier`; 0 is off.
    pub multiplier: f32,
    /// `dry_base`; below 1 is off (the server replaces such a value by 1.75 as llama-server does).
    pub base: f32,
    /// `dry_allowed_length`: a repeat of this many tokens or fewer is not penalized.
    pub allowed_length: usize,
    /// `dry_penalty_last_n`: how many of the latest tokens are scanned; 0 is off.
    pub penalty_last_n: usize,
    /// `dry_sequence_breakers`, resolved to ids.
    pub breakers: Arc<Breakers>,
}

impl Dry {
    /// Whether DRY changes anything (llama.cpp's `dry_enabled`).
    #[must_use]
    pub fn on(&self) -> bool {
        self.multiplier != 0.0 && self.base >= 1.0 && self.penalty_last_n > 0
    }
}

/// The samplers and chain order beyond [`SamplerParams`]; `Extras::default()` runs none of them,
/// in llama-server's default order, and leaves the chain of [`SamplerParams`] alone bit for bit.
#[derive(Debug, Clone, PartialEq)]
pub struct Extras {
    /// `typical_p`; 1 and above is off.
    pub typical_p: f32,
    /// `top_n_sigma`; 0 and below is off.
    pub top_n_sigma: f32,
    /// `xtc_probability`; 0 is off.
    pub xtc_probability: f32,
    /// `xtc_threshold`; above 0.5 is off.
    pub xtc_threshold: f32,
    /// `dynatemp_range`; 0 and below is off.
    pub dynatemp_range: f32,
    /// `dynatemp_exponent`.
    pub dynatemp_exponent: f32,
    /// `mirostat`.
    pub mirostat: Mirostat,
    /// `mirostat_tau`, the target surprise in bits.
    pub mirostat_tau: f32,
    /// `mirostat_eta`, the learning rate.
    pub mirostat_eta: f32,
    /// DRY; `None` is off.
    pub dry: Option<Dry>,
    /// The one token the penalties leave alone (`penalize_nl: false`: the newline), `None` for none.
    pub penalty_exempt: Option<u32>,
    /// The chain's order (`samplers`); `None` is llama-server's default. A sampler the list does
    /// not name does not run, whatever its field says.
    pub order: Option<Vec<Stage>>,
}

impl Default for Extras {
    /// llama.cpp's defaults (`common_params_sampling`): every sampler off.
    fn default() -> Self {
        Self {
            typical_p: 1.0,
            top_n_sigma: -1.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            mirostat: Mirostat::Off,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            dry: None,
            penalty_exempt: None,
            order: None,
        }
    }
}

impl Extras {
    /// Whether typical-p is on.
    #[must_use]
    pub fn typical_on(&self) -> bool {
        self.typical_p < 1.0
    }

    /// Whether top-n-sigma is on.
    #[must_use]
    pub fn sigma_on(&self) -> bool {
        self.top_n_sigma > 0.0
    }

    /// Whether XTC is on: llama.cpp skips it for a threshold above 0.5.
    #[must_use]
    pub fn xtc_on(&self) -> bool {
        self.xtc_probability > 0.0 && self.xtc_threshold <= 0.5
    }

    /// Whether dynamic temperature is on.
    #[must_use]
    pub fn dynatemp_on(&self) -> bool {
        self.dynatemp_range > 0.0
    }

    /// Whether DRY is on.
    #[must_use]
    pub fn dry_on(&self) -> bool {
        self.dry.as_ref().is_some_and(Dry::on)
    }

    /// Whether any sampler beyond [`SamplerParams`]' five is on (the chain order apart).
    #[must_use]
    pub fn any_on(&self) -> bool {
        self.mirostat != Mirostat::Off
            || self.typical_on()
            || self.sigma_on()
            || self.xtc_on()
            || self.dynatemp_on()
            || self.dry_on()
    }

    /// How many of the latest ids DRY scans, 0 when it is off: the history a request needs to hand
    /// the sampler beyond the penalties' own window.
    #[must_use]
    pub fn dry_window(&self) -> usize {
        self.dry
            .as_ref()
            .filter(|d| d.on() && self.mirostat == Mirostat::Off)
            .map_or(0, |d| d.penalty_last_n)
    }

    /// Whether the chain reads nothing of a row but its best logits and the penalties' window: no
    /// sampler beyond the five is on and the order is llama-server's default, or leaves out only
    /// samplers that are off. A row cut to its best `top_k` plus the window's ids then draws what
    /// the whole row draws; anything else reads the whole row.
    #[must_use]
    pub fn reads_best_only(&self, params: &SamplerParams) -> bool {
        !self.any_on() && self.plain_order(params)
    }

    /// Whether a request whose temperature is `<= 0` and whose penalties change nothing still
    /// takes the sampler's draw rather than the engine's argmax: DRY lowers the best candidate,
    /// XTC and typical-p can drop it, and a chain without `temperature` (or with dynamic
    /// temperature) draws at a temperature above 0 whatever the field says. Mirostat (which keeps
    /// the one candidate a temperature of 0 leaves it) and top-n-sigma (which keeps the best) answer
    /// the argmax.
    #[must_use]
    pub fn alters_greedy(&self, params: &SamplerParams) -> bool {
        if self.mirostat != Mirostat::Off {
            return false;
        }
        let stages = self.stages(params);
        stages
            .iter()
            .any(|s| matches!(s, Stage::Dry | Stage::Xtc | Stage::TypicalP))
            || !stages.contains(&Stage::Temperature)
            || self.dynatemp_on()
    }

    /// The stages that run, in order: the request's list (or the default one) without the samplers
    /// that change nothing at these values. `temperature` stays unless it divides by 1.
    #[must_use]
    pub fn stages(&self, params: &SamplerParams) -> Vec<Stage> {
        let order: &[Stage] = self.order.as_deref().unwrap_or(&Stage::DEFAULT_ORDER);
        let window = params.repeat_last_n > 0
            && (params.repeat_penalty != 1.0
                || params.frequency_penalty != 0.0
                || params.presence_penalty != 0.0);
        order
            .iter()
            .copied()
            .filter(|s| match s {
                Stage::Penalties => window,
                Stage::Dry => self.dry_on(),
                Stage::TopNSigma => self.sigma_on(),
                Stage::TopK => params.top_k > 0,
                Stage::TypicalP => self.typical_on(),
                Stage::TopP => params.top_p < 1.0,
                Stage::MinP => params.min_p > 0.0,
                Stage::Xtc => self.xtc_on(),
                Stage::Temperature => params.temperature != 1.0 || self.dynatemp_on(),
            })
            .collect()
    }

    /// Whether the chain at `params` is the one `Sampler`'s plain path runs (penalties, top-k,
    /// top-p, min-p, temperature, in that order): the stages that run are those of llama-server's
    /// default order with the new samplers off. A custom order without `temperature` draws at 1
    /// whatever the field says, which the plain path does only at 1 (where the stage is dropped
    /// from both lists).
    pub(crate) fn plain_order(&self, params: &SamplerParams) -> bool {
        self.stages(params) == Extras::default().stages(params)
    }

    /// The first parameter that is not a finite number in its range.
    pub(crate) fn check(&self) -> Result<(), ParamError> {
        let finite = |param, value: f32| {
            if value.is_finite() {
                Ok(())
            } else {
                Err(ParamError {
                    param,
                    value,
                    rule: "a finite number",
                })
            }
        };
        finite("typical_p", self.typical_p)?;
        finite("top_n_sigma", self.top_n_sigma)?;
        finite("xtc_probability", self.xtc_probability)?;
        finite("xtc_threshold", self.xtc_threshold)?;
        finite("dynatemp_range", self.dynatemp_range)?;
        finite("dynatemp_exponent", self.dynatemp_exponent)?;
        finite("mirostat_tau", self.mirostat_tau)?;
        finite("mirostat_eta", self.mirostat_eta)?;
        if let Some(d) = &self.dry {
            finite("dry_multiplier", d.multiplier)?;
            finite("dry_base", d.base)?;
        }
        Ok(())
    }
}
