//! Token sampling over one row of logits, in the order of the reference's
//! default chain (ik_llama.cpp `common/sampling.cpp`): the repetition,
//! frequency and presence penalties (`llama_sampling_prepare`), then top-k,
//! top-p, min-p and temperature
//! (`sampler_queue`, `samplers_sequence` in `common/sampling.h`), then a
//! seeded draw from the softmax of what survives
//! (`llama_sample_token_with_rng_impl`). Top-p and min-p therefore judge the
//! untempered logits, and top-p's probabilities are normalized over the
//! top-k survivors, not the vocabulary. Every stage keeps at least one
//! candidate (the reference's `min_keep = max(1, 0)`).
//!
//! A request that turns on one of the samplers beyond those five (typical-p, mirostat, DRY, XTC,
//! top-n-sigma, dynamic temperature: [`Extras`]), or names its own order, takes the general
//! chain of `chain.rs` instead; one that does not takes the path above, unchanged bit for bit
//! (`tests/pinned.rs`) and with no per-token cost beyond one branch.
//!
//! Candidates are ordered by (logit descending, id ascending) — the engine's
//! greedy tie rule (`argmax_take` in `crates/gpu/src/elem.rs`) — so a draw is
//! a function of the logits, the recent tokens and the seed alone, and
//! `top_k = 1` answers exactly what greedy answers.

use std::cmp::Ordering;
use std::fmt;

mod chain;
mod dry;
mod extras;
mod norm;

pub use extras::{Breakers, Dry, Extras, Mirostat, Stage};

/// The sampling chain's knobs. Each stage has a value that switches it off:
/// `temperature <= 0` is greedy (the argmax, after the penalties),
/// `top_k == 0` keeps every candidate, `top_p >= 1` and `min_p <= 0` keep
/// every candidate, and `repeat_last_n == 0`, or `repeat_penalty == 1` with
/// `frequency_penalty == 0` and `presence_penalty == 0`, penalizes nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerParams {
    /// Divides the surviving logits before the draw; `<= 0` samples greedily.
    pub temperature: f32,
    /// Keep the `top_k` best candidates; 0 keeps all.
    pub top_k: u32,
    /// Keep the smallest best-first prefix whose probability mass is `>= top_p`.
    pub top_p: f32,
    /// Drop candidates whose probability is below `min_p` times the best one's.
    pub min_p: f32,
    /// Divides a positive logit and multiplies a non-positive one, once per
    /// distinct token in the window.
    pub repeat_penalty: f32,
    /// Subtracted from a token's logit once per occurrence in the window.
    pub frequency_penalty: f32,
    /// Subtracted from a token's logit once if it occurs in the window.
    pub presence_penalty: f32,
    /// How many of the most recent tokens the penalty window covers.
    pub repeat_last_n: usize,
    /// Seeds the draw; the same seed and inputs give the same tokens.
    pub seed: u64,
}

impl Default for SamplerParams {
    /// The reference's defaults (`X_COMMON_PARAMS_SAMPLING`): temperature
    /// 0.8, top-k 40, top-p 0.95, min-p 0.05, no penalty over a 64-token
    /// window. The reference seeds from the clock by default; this
    /// one uses seed 0 so a default sampler is reproducible.
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 64,
            seed: 0,
        }
    }
}

impl SamplerParams {
    /// A logit `k` times in the window after the penalties
    /// (`llama_sampler_penalties_apply`): a logit `<= 0` is multiplied by the repetition
    /// penalty and a positive one divided by it, then `k * frequency + presence` is subtracted.
    fn penalized(&self, logit: f32, k: u32) -> f32 {
        let l = if logit <= 0.0 {
            logit * self.repeat_penalty
        } else {
            logit / self.repeat_penalty
        };
        sanitize(l - (k as f32 * self.frequency_penalty + self.presence_penalty))
    }

    /// Plain greedy decoding: the argmax of the logits as given.
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 0,
            seed: 0,
        }
    }
}

/// A parameter [`Sampler::new`] refuses, with the rule it breaks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamError {
    /// The field of [`SamplerParams`].
    pub param: &'static str,
    /// The value given.
    pub value: f32,
    /// What the field must be.
    pub rule: &'static str,
}

impl fmt::Display for ParamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sampler parameter {} = {} is invalid: {}",
            self.param, self.value, self.rule
        )
    }
}

impl std::error::Error for ParamError {}

/// One candidate token: its id and its logit after the repetition penalty
/// (before temperature).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Token id, the logit's index in the row.
    pub id: u32,
    /// The logit after the penalty; a NaN input reads as `-inf` here.
    pub logit: f32,
}

/// A seeded sampler. Its scratch is sized by the first call and reused, so
/// later calls over rows of the same length do not allocate.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplerParams,
    rng: Xoshiro256,
    cand: Vec<Candidate>,
    cum: Vec<f64>,
    // The row after the penalties; read only by a call that penalizes.
    row: Vec<f32>,
    // Occurrences of each token in the penalty window; zero again before `sample` returns.
    count: Vec<u32>,
    extras: Extras,
    plan: chain::Plan,
    // Mirostat's `mu`, the surprise it allows; `2 tau` until the first draw.
    mu: f64,
    // XTC's coin, a stream of its own.
    xtc_rng: Xoshiro256,
    dry: dry::Scratch,
    // Scratch of the chain's stages; `tmp` is also the plain chain's min-p survivors.
    prob: Vec<f64>,
    order: Vec<usize>,
    tmp: Vec<Candidate>,
}

impl Sampler {
    /// A sampler over `params`, or the first parameter that is not a finite
    /// number in its range.
    pub fn new(params: SamplerParams) -> Result<Self, ParamError> {
        Self::with_extras(params, Extras::default())
    }

    /// A sampler over `params` and the samplers and order of `extras`, or the first parameter
    /// that is not a finite number in its range. With `Extras::default()` it is [`Sampler::new`]'s.
    pub fn with_extras(params: SamplerParams, extras: Extras) -> Result<Self, ParamError> {
        let check = |param, value: f32, ok: bool, rule| {
            if ok {
                Ok(())
            } else {
                Err(ParamError { param, value, rule })
            }
        };
        let t = params.temperature;
        check("temperature", t, t.is_finite(), "a finite number")?;
        let p = params.top_p;
        check("top_p", p, p.is_finite(), "a finite number")?;
        let m = params.min_p;
        check(
            "min_p",
            m,
            m.is_finite() && m <= 1.0,
            "a finite number <= 1",
        )?;
        let r = params.repeat_penalty;
        check(
            "repeat_penalty",
            r,
            r.is_finite() && r > 0.0 && (1.0 / r).is_finite(),
            "a finite number > 0 with a finite reciprocal",
        )?;
        let f = params.frequency_penalty;
        check("frequency_penalty", f, f.is_finite(), "a finite number")?;
        let pr = params.presence_penalty;
        check("presence_penalty", pr, pr.is_finite(), "a finite number")?;
        extras.check()?;
        let plan = if extras.mirostat != Mirostat::Off {
            chain::Plan::Mirostat(extras.mirostat)
        } else if extras.any_on() || !extras.plain_order(&params) {
            chain::Plan::Chain(extras.stages(&params))
        } else {
            chain::Plan::Plain
        };
        Ok(Self {
            params,
            rng: Xoshiro256::seeded(params.seed),
            cand: Vec::new(),
            cum: Vec::new(),
            row: Vec::new(),
            count: Vec::new(),
            mu: 2.0 * f64::from(extras.mirostat_tau),
            xtc_rng: chain::xtc_rng(params.seed),
            dry: dry::Scratch::default(),
            prob: Vec::new(),
            order: Vec::new(),
            tmp: Vec::new(),
            extras,
            plan,
        })
    }

    /// The parameters this sampler was built with.
    #[must_use]
    pub fn params(&self) -> SamplerParams {
        self.params
    }

    /// The samplers and order beyond [`SamplerParams`] this sampler was built with.
    #[must_use]
    pub fn extras(&self) -> &Extras {
        &self.extras
    }

    /// Mirostat's `mu` after the draws so far; `None` unless mirostat is on.
    #[must_use]
    pub fn mirostat_mu(&self) -> Option<f64> {
        matches!(self.plan, chain::Plan::Mirostat(_)).then_some(self.mu)
    }

    /// The stages the chain runs, in order, for a request that does not take the plain path;
    /// `None` on the plain path (penalties, top-k, top-p, min-p, temperature) and for mirostat.
    #[must_use]
    pub fn stages(&self) -> Option<&[Stage]> {
        match &self.plan {
            chain::Plan::Chain(s) => Some(s),
            _ => None,
        }
    }

    /// Draw the next token from one row of `logits` (id = index), penalizing
    /// the tail of `recent` (the tokens the caller holds so far, oldest
    /// first: a server passes the prompt's tail followed by its generated
    /// ids). An empty row answers 0, as the engine's argmax does; ids past
    /// `u32::MAX` are not candidates. With `temperature <= 0` and no active
    /// penalty the answer is the engine's argmax bit for bit: the largest
    /// logit, ties to the lower id, a NaN never winning.
    #[must_use]
    pub fn sample(&mut self, logits: &[f32], recent: &[u32]) -> u32 {
        if !matches!(self.plan, chain::Plan::Plain) {
            return self.sample_chain(logits, recent);
        }
        let p = self.params;
        self.cand.clear();
        if logits.is_empty() {
            return 0;
        }
        let logits = &logits[..logits.len().min(ID_SPAN)];
        let window = &recent[recent.len().saturating_sub(p.repeat_last_n)..];
        let penalize = !window.is_empty()
            && (p.repeat_penalty != 1.0 || p.frequency_penalty != 0.0 || p.presence_penalty != 0.0);
        if p.temperature <= 0.0 && !penalize {
            let (id, logit) = argmax(ids(logits));
            self.cand.push(Candidate { id, logit });
            return id;
        }
        let k = p.top_k as usize;
        let lowering =
            p.repeat_penalty >= 1.0 && p.frequency_penalty >= 0.0 && p.presence_penalty >= 0.0;
        if penalize && lowering && (p.temperature <= 0.0 || (k > 0 && k < logits.len())) {
            let n = logits.len();
            if self.count.len() < n {
                self.count.resize(n, 0);
            }
            let exempt = self.extras.penalty_exempt;
            for &t in window {
                if exempt != Some(t) {
                    let i = t as usize;
                    if i < n {
                        self.count[i] += 1;
                    }
                }
            }
            let drawn = if p.temperature <= 0.0 {
                let (mut best_i, mut best_v) = (0u32, f32::NEG_INFINITY);
                for (id, &v) in (0..=u32::MAX).zip(logits) {
                    if v >= best_v {
                        let c = self.count[id as usize];
                        let s = sanitize(v);
                        let l = if c > 0 { p.penalized(s, c) } else { s };
                        if l > best_v {
                            best_i = id;
                            best_v = l;
                        }
                    }
                }
                self.cand.push(Candidate {
                    id: best_i,
                    logit: best_v,
                });
                Some(best_i)
            } else {
                top_k_penalized(&mut self.cand, logits, k, &self.count, p);
                None
            };
            for &t in window {
                let i = t as usize;
                if i < n {
                    self.count[i] = 0;
                }
            }
            return drawn.unwrap_or_else(|| {
                self.top_p_min_p();
                self.draw()
            });
        }
        if penalize {
            self.penalize(logits, window);
        }
        let row = if penalize { &self.row[..] } else { logits };
        if p.temperature <= 0.0 {
            let (id, logit) = argmax(ids(row));
            self.cand.push(Candidate { id, logit });
            return id;
        }
        if k > 0 && k < row.len() {
            top_k(&mut self.cand, row, k);
        } else if let Some(id) = (p.min_p <= 0.0 && row.len() >= 4 * HEAD)
            .then(|| draw_head(&mut self.cand, &mut self.cum, &mut self.rng, row, p))
            .flatten()
        {
            return id;
        } else {
            self.cand.clear();
            self.cand.extend(ids(row).map(|(id, v)| Candidate {
                id,
                logit: sanitize(v),
            }));
        }
        self.top_p_min_p();
        self.draw()
    }

    /// Draw the next token directly from a row's best `(id, logit)` candidates
    /// (e.g. a GPU top-K list), without materializing or scanning a full
    /// vocabulary row.
    ///
    /// Returns `None` when the sampler runs a non-plain chain (DRY, XTC,
    /// Mirostat, top-n-sigma, typical-p, dynamic temperature, or a custom stage
    /// order), where the full vocabulary row is required. On a plain chain
    /// whose candidate list covers `top_k` plus any penalized ids, the draw
    /// matches [`Sampler::sample`] bit for bit.
    #[must_use]
    pub fn sample_best(&mut self, cands: &[(u32, f32)], recent: &[u32]) -> Option<u32> {
        if !matches!(self.plan, chain::Plan::Plain) {
            return None;
        }
        let p = self.params;
        self.cand.clear();
        if cands.is_empty() {
            return Some(0);
        }
        let window = self.penalty_window(recent);
        self.cand.reserve(cands.len());
        for &(id, v) in cands {
            let logit = self.listed_logit(id, v, window);
            self.cand.push(Candidate { id, logit });
        }
        if p.temperature <= 0.0 {
            let (id, logit) = argmax(self.cand.iter().map(|c| (c.id, c.logit)));
            self.cand.clear();
            self.cand.push(Candidate { id, logit });
            return Some(id);
        }
        let k = p.top_k as usize;
        if k > 0 && k < self.cand.len() {
            self.cand.select_nth_unstable_by(k - 1, best_first);
            self.cand.truncate(k);
        }
        self.cand.sort_unstable_by(best_first);
        self.top_p_min_p();
        Some(self.draw())
    }

    /// The draw [`Sampler::sample`] makes from a row of `n` logits that holds `-inf` at every id
    /// a rule forbids, from `allowed`, the ids of the row's best-first list that the rule allows
    /// with the logits the row has there, and `last`, the last entry of that list, allowed or
    /// not. `None` where the list does not decide the draw: then nothing is drawn, the sampler
    /// stands as it stood, and the caller asks [`Sampler::sample`] for the whole masked row.
    ///
    /// Why the id is the whole row's. The list is complete to its length: an id it does not hold
    /// ranks after `last`, by a lower logit or by a higher id at the same one. Penalties that
    /// only lower keep it there, and a forbidden id is at `-inf`. So the allowed ids that still
    /// rank at or before `last` once penalized are the masked row's best ones, in order, with
    /// nothing between them:
    ///
    /// - At temperature 0 the first of them is the argmax.
    /// - `top_k` of them are the chain's top-k survivors, and the rest of the chain runs on them
    ///   as it does in [`Sampler::sample`].
    /// - Fewer of them than `top_k` are its first survivors, and those after them hold logits no
    ///   higher than `last`'s: top-p's normalizer lies between the sum over the known ones and
    ///   that sum with every missing one at `last`'s weight. The draw is made where both ends cut
    ///   the survivors at one known candidate, or where min-p drops everything as low as `last`.
    ///
    /// It never decides for a chain other than the plain one, a penalty that can raise a logit,
    /// no top-k (`top_k` 0, or `n` and more), and a list with no allowed id at a finite logit.
    #[must_use]
    pub fn sample_allowed(
        &mut self,
        allowed: &[(u32, f32)],
        last: (u32, f32),
        n: usize,
        recent: &[u32],
    ) -> Option<u32> {
        if !matches!(self.plan, chain::Plan::Plain) {
            return None;
        }
        let p = self.params;
        let greedy = p.temperature <= 0.0;
        let k = p.top_k as usize;
        let window = self.penalty_window(recent);
        let lowering =
            p.repeat_penalty >= 1.0 && p.frequency_penalty >= 0.0 && p.presence_penalty >= 0.0;
        if (!window.is_empty() && !lowering) || (!greedy && (k == 0 || k >= n)) {
            return None;
        }
        let last = Candidate {
            id: last.0,
            logit: sanitize(last.1),
        };
        self.cand.clear();
        for &(id, v) in allowed {
            let logit = self.listed_logit(id, v, window);
            let c = Candidate { id, logit };
            if logit > f32::NEG_INFINITY && best_first(&c, &last).is_le() {
                self.cand.push(c);
            }
        }
        self.cand.sort_unstable_by(best_first);
        let best = *self.cand.first().filter(|c| c.logit.is_finite())?;
        if greedy {
            self.cand.truncate(1);
            return Some(best.id);
        }
        if self.cand.len() >= k {
            self.cand.truncate(k);
            self.top_p_min_p();
        } else {
            let keep = self.closed_by(best.logit, last.logit, k - self.cand.len())?;
            self.cand.truncate(keep);
        }
        Some(self.draw())
    }

    /// How many of `cand`, the first top-k survivors sorted best first with `max` the best one's
    /// logit, top-p and min-p keep when `missing` more survivors follow them, none over `most`:
    /// `None` where the cut depends on what those hold, or falls among them.
    fn closed_by(&self, max: f32, most: f32, missing: usize) -> Option<usize> {
        let p = self.params;
        let floor = if p.min_p > 0.0 {
            max + p.min_p.ln()
        } else {
            f32::NEG_INFINITY
        };
        let known = &self.cand[..self.cand.partition_point(|c| c.logit >= floor)];
        // Whether min-p drops every survivor that is not known.
        let alone = p.min_p > 0.0 && most < floor;
        if p.top_p >= 1.0 {
            return alone.then_some(known.len());
        }
        // The normalizer is summed best first: each addend rounds monotonically, so it lies
        // between the known sum alone and the known sum followed by `missing` of the largest
        // weight a missing one can have (an `exp` is within an ulp, which the factor covers).
        let least: f64 = self.cand.iter().map(|c| weight(c.logit, max, 1.0)).sum();
        let each = weight(most, max, 1.0) * (1.0 + 4.0 * f64::EPSILON);
        let largest = (0..missing).fold(least, |sum, _| sum + each);
        let target = f64::from(p.top_p);
        let cut = |norm| norm::reached(known, max, target, norm);
        let (first, second) = (cut(least), cut(largest));
        if alone {
            let whole = known.len();
            let keep = first.unwrap_or(whole);
            return (keep == second.unwrap_or(whole)).then_some(keep);
        }
        second.filter(|_| first == second)
    }

    /// The tail of `recent` the penalties read, empty where the sampler penalizes nothing.
    fn penalty_window<'r>(&self, recent: &'r [u32]) -> &'r [u32] {
        let p = &self.params;
        if p.repeat_penalty == 1.0 && p.frequency_penalty == 0.0 && p.presence_penalty == 0.0 {
            return &[];
        }
        &recent[recent.len().saturating_sub(p.repeat_last_n)..]
    }

    /// The logit `v` a list holds for `id`, after the penalties over `window`
    /// ([`Sampler::penalty_window`]).
    fn listed_logit(&self, id: u32, v: f32, window: &[u32]) -> f32 {
        let logit = sanitize(v);
        if window.is_empty() || self.extras.penalty_exempt == Some(id) {
            return logit;
        }
        match window.iter().fold(0u32, |n, &t| n + u32::from(t == id)) {
            0 => logit,
            count => self.params.penalized(logit, count),
        }
    }

    /// The candidates the last [`sample`](Self::sample) drew from, best first
    /// (logit descending, id ascending). After a greedy call this is the one
    /// token it chose; of a long row that nothing cuts, the best 1024 when the
    /// draw fell among them.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate] {
        &self.cand
    }

    /// `self.row` as the reference's penalties
    /// (`llama_sample_repetition_penalties_impl`, llama.cpp's
    /// `llama_sampler_penalties_apply`) leave `logits`: once per distinct
    /// in-vocabulary token of `window`, occurring `count` times, a logit `<= 0`
    /// is multiplied by the repetition penalty and a positive one divided by
    /// it, then `count * frequency + presence` is subtracted, in `f32`.
    fn penalize(&mut self, logits: &[f32], window: &[u32]) {
        self.row.clear();
        self.row.extend(logits.iter().map(|&v| sanitize(v)));
        self.penalize_row(window);
    }

    /// The penalties over `self.row` in place; the token `extras.penalty_exempt` names (the
    /// newline of `penalize_nl: false`) keeps the logit it had before them.
    fn penalize_row(&mut self, window: &[u32]) {
        let p = self.params;
        let n = self.row.len();
        let saved = self
            .extras
            .penalty_exempt
            .and_then(|e| self.row.get(e as usize).map(|&v| (e as usize, v)));
        if self.count.len() < n {
            self.count.resize(n, 0);
        }
        for &t in window {
            let i = t as usize;
            if i < n {
                self.count[i] += 1;
            }
        }
        for &t in window {
            let i = t as usize;
            if i < n && self.count[i] > 0 {
                let k = self.count[i];
                self.count[i] = 0;
                self.row[i] = p.penalized(self.row[i], k);
            }
        }
        if let Some((i, v)) = saved {
            self.row[i] = v;
        }
    }

    /// Top-p, then min-p, leaving the survivors sorted best first.
    ///
    /// Both keep a best-first prefix of the top-k survivors: top-p the
    /// shortest one whose mass (normalized over all top-k survivors,
    /// `llama_sample_top_p_impl`) reaches `top_p`, min-p the ones whose logit
    /// is `>= max + ln(min_p)` (`llama_sample_min_p_impl`, sorted path). The
    /// chain's answer is the shorter prefix, so min-p filters first and only
    /// its survivors are sorted; top-p's normalizer is the one over every
    /// top-k survivor, so its cut is the one the reference makes. Beside a
    /// min-p cut over [`norm::BRACKET_MIN`] candidates or more the normalizer
    /// is bounded instead of summed, and summed only for a cut its bounds
    /// cannot decide ([`norm`]).
    fn top_p_min_p(&mut self) {
        let p = self.params;
        let max = self
            .cand
            .iter()
            .fold(f32::NEG_INFINITY, |m, c| m.max(c.logit));
        if !max.is_finite() {
            // Every candidate is -inf, or one is +inf: no softmax exists, and
            // the best candidate is the only one with a meaning.
            let best = self.cand.iter().copied().min_by(best_first);
            self.cand.clear();
            self.cand.extend(best);
            return;
        }
        if p.top_p < 1.0 && p.min_p > 0.0 && self.cand.len() >= norm::BRACKET_MIN {
            self.top_p_min_p_bracketed(max);
            return;
        }
        let top_p = p.top_p < 1.0;
        let total: f64 = if top_p {
            self.cand.iter().map(|c| weight(c.logit, max, 1.0)).sum()
        } else {
            0.0
        };
        if p.min_p > 0.0 {
            let floor = max + p.min_p.ln();
            self.cand.retain(|c| c.logit >= floor);
        }
        self.cand.sort_unstable_by(best_first);
        if top_p {
            let keep = norm::keep(&self.cand, max, f64::from(p.top_p), total);
            self.cand.truncate(keep);
        }
    }

    /// [`top_p_min_p`](Self::top_p_min_p) for a long list beside min-p: the normalizer
    /// bounded instead of summed ([`norm`]), and summed only for a cut its bounds cannot
    /// decide. The min-p survivors go to `tmp`, so `cand` keeps the order the reference sums
    /// its normalizer in. Kept out of line: the short lists' path stays as it was.
    #[inline(never)]
    fn top_p_min_p_bracketed(&mut self, max: f32) {
        let p = self.params;
        let target = f64::from(p.top_p);
        let floor = max + p.min_p.ln();
        let bracket = norm::Bracket::of(&self.cand, max);
        self.tmp.clear();
        self.tmp
            .extend(self.cand.iter().copied().filter(|c| c.logit >= floor));
        self.tmp.sort_unstable_by(best_first);
        let keep = norm::keep_bracketed(&self.tmp, max, target, bracket).unwrap_or_else(|| {
            let total = self.cand.iter().map(|c| weight(c.logit, max, 1.0)).sum();
            norm::keep(&self.tmp, max, target, total)
        });
        self.cand.clear();
        self.cand.extend_from_slice(&self.tmp[..keep]);
    }

    /// Temperature, softmax and a seeded draw over the sorted survivors
    /// (`llama_sample_temp_impl`, `llama_sample_token_with_rng_impl`). A single
    /// survivor is returned without drawing.
    fn draw(&mut self) -> u32 {
        let inv_t = 1.0 / f64::from(self.params.temperature);
        let i = self.draw_at(inv_t);
        self.cand.get(i).map_or(0, |c| c.id)
    }

    /// The index in `cand` (sorted, best first) of a seeded draw from the softmax of its logits
    /// scaled by `inv_t`; 0 for one candidate, which draws nothing. Leaves the running sums of
    /// the weights in `cum`.
    fn draw_at(&mut self, inv_t: f64) -> usize {
        let [first, rest @ ..] = self.cand.as_slice() else {
            return 0;
        };
        if rest.is_empty() {
            return 0;
        }
        let max = first.logit;
        self.cum.clear();
        let mut total = 0.0;
        for c in &self.cand {
            total += weight(c.logit, max, inv_t);
            self.cum.push(total);
        }
        let u = self.rng.next_f64() * total;
        // `u < total` in exact arithmetic; the clamp covers a product that
        // rounds up to `total` (the reference pads its last bin for the same reason).
        self.cum
            .partition_point(|&c| c <= u)
            .min(self.cand.len() - 1)
    }

    /// The share of candidate `i` in the draw [`draw_at`](Self::draw_at) just made.
    fn draw_share(&self, i: usize) -> f64 {
        match (self.cum.get(i), self.cum.last()) {
            (Some(&c), Some(&total)) if self.cand.len() > 1 => {
                (c - if i > 0 { self.cum[i - 1] } else { 0.0 }) / total
            }
            _ => 1.0,
        }
    }
}

/// Rows are cut here: ids stop at `u32::MAX`.
const ID_SPAN: usize = (u32::MAX as usize).saturating_add(1);

/// The best candidates [`draw_head`] sorts of a row no top-k cuts.
const HEAD: usize = 1024;

/// The draw over a whole row that neither top-k nor min-p cuts, from its [`HEAD`] best alone: the
/// id the full sort's draw gives, or `None`, nothing drawn, when the normalizer's bounds
/// ([`norm`]) cannot place top-p's cut or the draw inside the head. `cand` is left the sorted
/// head, or top-p's cut of it.
#[inline(never)]
fn draw_head(
    cand: &mut Vec<Candidate>,
    cum: &mut Vec<f64>,
    rng: &mut Xoshiro256,
    row: &[f32],
    p: SamplerParams,
) -> Option<u32> {
    top_k(cand, row, HEAD);
    let max = cand[0].logit;
    if !max.is_finite() {
        return None;
    }
    let inv_t = 1.0 / f64::from(p.temperature);
    let whole = p.top_p >= 1.0;
    if !whole {
        let norm = norm::Bracket::of_row(row, max, 1.0);
        let keep = norm::keep_bracketed(cand, max, f64::from(p.top_p), norm)?;
        if keep == HEAD {
            return None;
        }
        cand.truncate(keep);
        if keep == 1 {
            return Some(cand[0].id);
        }
    }
    cum.clear();
    let mut total = 0.0;
    for c in &*cand {
        total += weight(c.logit, max, inv_t);
        cum.push(total);
    }
    let (lo, hi) = if whole {
        norm::Bracket::of_row(row, max, inv_t).bounds()
    } else {
        (total, total)
    };
    // The full sort's running sums open on `cum`, and its total lies in `lo..=hi`: a draw both
    // ends place at one index is that index.
    let mut next = rng.clone();
    let r = next.next_f64();
    let at = |norm: f64| cum.partition_point(|&c| c <= r * norm);
    let i = at(lo);
    if i != at(hi) || (whole && i == HEAD) {
        return None;
    }
    *rng = next;
    Some(cand[i.min(cand.len() - 1)].id)
}

/// Logits per reject test of the top-k scan.
const LANES: usize = 16;
const STEP: u32 = LANES as u32;

/// The scan's buffer is cut back to `top_k` once it holds this many candidates or
/// four times `top_k`, whichever is more, so a cut costs O(1) per admitted logit.
const SCAN_MIN: usize = 1024;

/// `cand` becomes the `k` best of `row` (`0 < k < row.len()`) sanitized, best
/// first, from one scan over the row.
///
/// The scan buffers every logit above a threshold, the k-th best at the last cut;
/// until the first cut everything enters. Ids rise along the scan, so a logit equal
/// to the threshold ranks below the k-th best and need not enter, and one vectorized
/// compare skips a block of `LANES` logits none of which passes. A cut orders by
/// [`best_first`], a total order, so the survivors are the set a selection over the
/// whole row gives.
fn top_k(cand: &mut Vec<Candidate>, row: &[f32], k: usize) {
    let cap = k.saturating_mul(4).max(SCAN_MIN);
    cand.clear();
    cand.reserve(cap.min(row.len()) + LANES);
    let mut scan = Scan {
        cand,
        k,
        cap,
        thr: f32::NEG_INFINITY,
        armed: false,
    };
    let (blocks, rest) = row.as_chunks::<LANES>();
    let mut base = 0u32;
    for block in blocks {
        scan.block(base, block);
        base = base.wrapping_add(STEP);
    }
    scan.block(base, rest);
    scan.keep_best();
    scan.cand.sort_unstable_by(best_first);
}

/// Zero-copy [`top_k`] with lowering penalties (`repeat_penalty >= 1.0`,
/// `frequency_penalty >= 0.0`, `presence_penalty >= 0.0`): because lowering
/// penalties never raise a logit, any 16-lane block with all raw values `<= thr`
/// can be skipped without copying the vocabulary row or touching `count`.
fn top_k_penalized(
    cand: &mut Vec<Candidate>,
    row: &[f32],
    k: usize,
    count: &[u32],
    p: SamplerParams,
) {
    let cap = k.saturating_mul(4).max(SCAN_MIN);
    cand.clear();
    cand.reserve(cap.min(row.len()) + LANES);
    let mut scan = Scan {
        cand,
        k,
        cap,
        thr: f32::NEG_INFINITY,
        armed: false,
    };
    let (blocks, rest) = row.as_chunks::<LANES>();
    let mut base = 0u32;
    for block in blocks {
        scan.block_penalized(base, block, count, p);
        base = base.wrapping_add(STEP);
    }
    scan.block_penalized(base, rest, count, p);
    scan.keep_best();
    scan.cand.sort_unstable_by(best_first);
}

struct Scan<'a> {
    cand: &'a mut Vec<Candidate>,
    k: usize,
    cap: usize,
    // The k-th best logit at the last cut; read only once `armed`.
    thr: f32,
    armed: bool,
}

impl Scan<'_> {
    #[inline(always)]
    fn block(&mut self, base: u32, logits: &[f32]) {
        let thr = self.thr;
        if self.armed && !logits.iter().fold(false, |any, &v| any | (v > thr)) {
            return;
        }
        for (id, &v) in (base..=u32::MAX).zip(logits) {
            let logit = sanitize(v);
            if !self.armed || logit > thr {
                self.cand.push(Candidate { id, logit });
            }
        }
        if self.cand.len() >= self.cap {
            self.keep_best();
            self.thr = self.cand[self.k - 1].logit;
            self.armed = true;
        }
    }

    #[inline(always)]
    fn block_penalized(&mut self, base: u32, logits: &[f32], count: &[u32], p: SamplerParams) {
        let thr = self.thr;
        if self.armed && !logits.iter().fold(false, |any, &v| any | (v > thr)) {
            return;
        }
        for (id, &v) in (base..=u32::MAX).zip(logits) {
            let s = sanitize(v);
            let c = count[id as usize];
            let logit = if c > 0 { p.penalized(s, c) } else { s };
            if !self.armed || logit > thr {
                self.cand.push(Candidate { id, logit });
            }
        }
        if self.cand.len() >= self.cap {
            self.keep_best();
            self.thr = self.cand[self.k - 1].logit;
            self.armed = true;
        }
    }

    /// Cut the buffer back to its `k` best; the k-th best ends at index `k - 1`.
    fn keep_best(&mut self) {
        if self.cand.len() > self.k {
            self.cand.select_nth_unstable_by(self.k - 1, best_first);
            self.cand.truncate(self.k);
        }
    }
}

/// `best` becomes the `k` best `(id, logit)` pairs of `row`, all of them where it holds no more,
/// best first: the larger logit, the lower id at equal ones, `-0.0` read as `+0.0` and a NaN as
/// `-inf`. The list a device computes beside its argmax, from a row the host holds, for
/// [`Sampler::sample_allowed`].
pub fn best_of(row: &[f32], k: usize, best: &mut Vec<Candidate>) {
    best.clear();
    let row = &row[..row.len().min(ID_SPAN)];
    if k == 0 {
        return;
    }
    if k < row.len() {
        top_k(best, row, k);
        return;
    }
    best.extend(ids(row).map(|(id, v)| Candidate {
        id,
        logit: sanitize(v),
    }));
    best.sort_unstable_by(best_first);
}

/// `(id, logit)` pairs of a row; ids stop at `u32::MAX`.
fn ids(logits: &[f32]) -> impl Iterator<Item = (u32, f32)> + '_ {
    (0..=u32::MAX).zip(logits.iter().copied())
}

/// The engine's greedy rule (`argmax_take`): a strictly greater value wins, an
/// equal one wins at a lower id; the running best starts at `(0, -inf)`, so a
/// NaN never wins and an all-`-inf` or all-NaN row answers id 0. The server's
/// drafted picks take a greedy request's id by it.
pub fn argmax(xs: impl Iterator<Item = (u32, f32)>) -> (u32, f32) {
    let (mut best_i, mut best_v) = (0u32, f32::NEG_INFINITY);
    for (i, v) in xs {
        if v > best_v || (v == best_v && i < best_i) {
            best_i = i;
            best_v = v;
        }
    }
    (best_i, best_v)
}

/// A logit as the candidate order sees it: NaN as `-inf` (it can never win,
/// as in [`argmax`]) and `-0.0` as `+0.0` (they tie, as `==` says), so
/// `total_cmp` agrees with the greedy rule on every input.
fn sanitize(v: f32) -> f32 {
    if v.is_nan() {
        f32::NEG_INFINITY
    } else {
        v + 0.0
    }
}

/// Logit descending, then id ascending — a total order on sanitized candidates.
fn best_first(a: &Candidate, b: &Candidate) -> Ordering {
    b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id))
}

/// `exp((logit - max) · inv_t)`, the unnormalized softmax weight.
fn weight(logit: f32, max: f32, inv_t: f64) -> f64 {
    (f64::from(logit - max) * inv_t).exp()
}

/// xoshiro256** (Blackman and Vigna), seeded through splitmix64.
#[derive(Debug, Clone)]
struct Xoshiro256 {
    s: [u64; 4],
}

impl Xoshiro256 {
    fn seeded(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in `[0, 1)` from the top 53 bits.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}
