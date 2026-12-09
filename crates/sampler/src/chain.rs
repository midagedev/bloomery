//! The chain a request runs when it turns on a sampler beyond the five of the plain path, or gives
//! its own order: each [`Stage`] over the candidates in the order the request names, then a seeded
//! draw; and mirostat, which replaces the chain with temperature and its own draw.
//!
//! Semantics are llama.cpp's (`src/llama-sampler.cpp`, `common/sampling.cpp` at commit
//! 610149b69 of 2026-12-07); the formulas are in each stage's comment and the quirks followed
//! are named where they are. The candidates start as the whole row (`Shape::Full`: only the
//! working row exists, so penalties, DRY and top-n-sigma work in place and top-k is the plain
//! path's one-scan selection), and become a list the first time a stage needs one.
//!
//! Per-token cost, `V` the vocabulary, `K` the survivors of top-k, `n` DRY's window:
//! one copy of the row (`V`), then per stage: penalties `W` (the window), DRY `O(n)`, top-n-sigma
//! `2V`, top-k one scan `V`, typical-p `O(K log K)`, top-p/min-p/XTC/temperature `O(K)` after a
//! sort `O(K log K)` the first of them pays, dynamic temperature `O(K)`; a stage that runs while the
//! row is still whole (a custom order, or no top-k) pays `V` for the list and `V log V` for a sort.
//! The plain path never comes here, so a request that turns none of this on pays none of it.

use crate::dry;
use crate::extras::{Mirostat, Stage};
use crate::{
    Candidate, ID_SPAN, Sampler, Xoshiro256, best_first, exact_weight, ids, sanitize,
    top_k as scan_top_k, weight,
};

/// What the candidates are right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Every id of the row, in `Sampler::row`; `cand` is not in use.
    Full,
    /// `cand`, in no order a stage may rely on.
    Unsorted,
    /// `cand`, best first (logit descending, id ascending).
    Sorted,
}

/// How a request's stages are run, fixed when the sampler is built.
#[derive(Debug, Clone)]
pub(crate) enum Plan {
    /// The five-stage chain of `lib.rs`.
    Plain,
    /// These stages, in this order.
    Chain(Vec<Stage>),
    /// Mirostat: temperature, then its own draw. Penalties, DRY, XTC, top-k, top-p, min-p and
    /// dynamic temperature do not run, as in llama.cpp (`common_sampler_init` builds that chain
    /// instead of the list when `mirostat` is on).
    Mirostat(Mirostat),
}

/// Bytes that make a sampler's own stream differ from the draw's, so XTC's coin and the draw do
/// not share numbers (llama.cpp's XTC has its own generator too).
const XTC_STREAM: u64 = 0x58_54_43_5F_53_54_52_4D;

pub(crate) fn xtc_rng(seed: u64) -> Xoshiro256 {
    Xoshiro256::seeded(seed ^ XTC_STREAM)
}

impl Sampler {
    /// The chain's draw over one row: see the module comment.
    pub(crate) fn sample_chain(&mut self, logits: &[f32], recent: &[u32]) -> u32 {
        self.cand.clear();
        if logits.is_empty() {
            return 0;
        }
        let logits = &logits[..logits.len().min(ID_SPAN)];
        self.row.clear();
        self.row.extend(logits.iter().map(|&v| sanitize(v)));
        match std::mem::replace(&mut self.plan, Plan::Plain) {
            Plan::Plain => unreachable!("the plain path does not come here"),
            Plan::Mirostat(m) => {
                let id = self.mirostat(m);
                self.plan = Plan::Mirostat(m);
                id
            }
            Plan::Chain(stages) => {
                let id = self.run_stages(&stages, recent);
                self.plan = Plan::Chain(stages);
                id
            }
        }
    }

    fn run_stages(&mut self, stages: &[Stage], recent: &[u32]) -> u32 {
        let p = self.params;
        let mut shape = Shape::Full;
        let mut inv_t = 1.0f64;
        for (at, &stage) in stages.iter().enumerate() {
            match stage {
                Stage::Penalties => {
                    let window = &recent[recent.len().saturating_sub(p.repeat_last_n)..];
                    if shape == Shape::Full {
                        self.penalize_row(window);
                    } else {
                        self.penalize_list(window, &mut shape);
                    }
                }
                Stage::Dry => self.dry_stage(recent, &mut shape),
                Stage::TopNSigma => self.top_n_sigma(&mut shape),
                Stage::TopK => self.top_k_stage(&mut shape),
                Stage::TypicalP => self.typical(&mut shape),
                Stage::TopP => self.top_p(&mut shape),
                Stage::MinP => self.min_p(&mut shape),
                Stage::Xtc => self.xtc(&mut shape),
                Stage::Temperature => {
                    let last = at + 1 == stages.len();
                    if let Some(t) = self.temperature(&mut shape, last) {
                        inv_t = t;
                    }
                }
            }
        }
        self.list(&mut shape);
        if shape != Shape::Sorted {
            self.cand.sort_unstable_by(best_first);
        }
        if !self.cand[0].logit.is_finite() {
            // No softmax exists (every candidate -inf, or one +inf): the best is the only one with a meaning.
            self.cand.truncate(1);
        }
        let i = self.draw_at(inv_t);
        self.cand[i].id
    }

    /// `cand` as the list of the whole row if it is still whole.
    fn list(&mut self, shape: &mut Shape) {
        if *shape == Shape::Full {
            self.cand.clear();
            self.cand
                .extend(ids(&self.row).map(|(id, logit)| Candidate { id, logit }));
            *shape = Shape::Unsorted;
        }
    }

    fn sort(&mut self, shape: &mut Shape) {
        self.list(shape);
        if *shape != Shape::Sorted {
            self.cand.sort_unstable_by(best_first);
            *shape = Shape::Sorted;
        }
    }

    /// The best logit if it is a number a softmax can start from; else `cand` is cut to its best
    /// and `None` comes back.
    fn finite_max(&mut self) -> Option<f32> {
        let max = self
            .cand
            .iter()
            .fold(f32::NEG_INFINITY, |m, c| m.max(c.logit));
        if max.is_finite() {
            return Some(max);
        }
        let best = self.cand.iter().copied().min_by(best_first);
        self.cand.clear();
        self.cand.extend(best);
        None
    }

    /// The penalties of the plain path on candidates that are a list (a custom order put them
    /// after a stage that cut the row): once per distinct window token present. A candidate whose
    /// logit moved may no longer be where the order of a sorted list puts it, so the list is
    /// unsorted from then on, as in llama.cpp (`penalties_apply` ends in `sorted = false`).
    fn penalize_list(&mut self, window: &[u32], shape: &mut Shape) {
        let n = self.row.len();
        if self.count.len() < n {
            self.count.resize(n, 0);
        }
        for &t in window {
            if let Some(c) = self.count.get_mut(t as usize) {
                *c += 1;
            }
        }
        let exempt = self.extras.penalty_exempt;
        let mut moved = false;
        for c in &mut self.cand {
            let k = self.count.get(c.id as usize).copied().unwrap_or(0);
            if k > 0 && Some(c.id) != exempt {
                c.logit = self.params.penalized(c.logit, k);
                moved = true;
            }
        }
        for &t in window {
            if let Some(c) = self.count.get_mut(t as usize) {
                *c = 0;
            }
        }
        if moved && *shape == Shape::Sorted {
            *shape = Shape::Unsorted;
        }
    }

    /// DRY ([`dry`]): lowers the logit of every token that would extend a repeat. On a list, a
    /// candidate it lowered may no longer be where a sorted list puts it: the list is unsorted
    /// from then on, as in llama.cpp (`dry_apply` ends in `sorted = false`).
    fn dry_stage(&mut self, recent: &[u32], shape: &mut Shape) {
        let Some(d) = &self.extras.dry else { return };
        let pens = dry::penalties(d, recent, &mut self.dry);
        if pens.is_empty() {
            return;
        }
        if *shape == Shape::Full {
            for &(t, pen) in pens {
                if let Some(l) = self.row.get_mut(t as usize) {
                    *l = sanitize(*l - pen);
                }
            }
        } else {
            let mut moved = false;
            for c in &mut self.cand {
                if let Ok(i) = pens.binary_search_by_key(&c.id, |&(t, _)| t) {
                    c.logit = sanitize(c.logit - pens[i].1);
                    moved = true;
                }
            }
            if moved && *shape == Shape::Sorted {
                *shape = Shape::Unsorted;
            }
        }
    }

    /// Top-n-sigma (`llama_sampler_top_n_sigma_apply`): with `max` the best logit and `mean`,
    /// `sigma` over the logits that are not `-inf` (as llama.cpp counts them), every candidate
    /// below `max - n * sigma` gets `-inf`. They stay candidates (dynamic temperature counts them).
    /// One candidate or `n <= 0` changes nothing. Sums are in `f64` (llama.cpp's are `f32`).
    fn top_n_sigma(&mut self, shape: &mut Shape) {
        let n = f64::from(self.extras.top_n_sigma);
        let masked = if *shape == Shape::Full {
            mask_sigma(&mut self.row, |l| *l, |l, v| *l = v, n)
        } else {
            mask_sigma(&mut self.cand, |c| c.logit, |c, v| c.logit = v, n)
        };
        if masked && *shape == Shape::Sorted {
            // The masked tail is all -inf now: its order is no longer by logit.
            *shape = Shape::Unsorted;
        }
    }

    /// Top-k (`llama_sampler_top_k_apply`): `k <= 0` changes nothing; else the `k` best, sorted.
    /// A whole row takes the plain path's one-scan selection.
    fn top_k_stage(&mut self, shape: &mut Shape) {
        let k = self.params.top_k as usize;
        if k == 0 {
            return;
        }
        if *shape == Shape::Full {
            if k < self.row.len() {
                scan_top_k(&mut self.cand, &self.row, k);
                *shape = Shape::Sorted;
            }
            return;
        }
        if k < self.cand.len() {
            if *shape == Shape::Unsorted {
                self.cand.select_nth_unstable_by(k - 1, best_first);
            }
            self.cand.truncate(k);
        }
        self.sort(shape);
    }

    /// Locally typical sampling (`llama_sampler_typical_apply`): with `p_i` the softmax, `H` the
    /// entropy `-sum p ln p` and the shifted score `|-ln p_i - H|`, keep the candidates with the
    /// smallest scores until their mass exceeds `typical_p` (strictly: llama.cpp's `cum_sum > p`),
    /// and leave them in that order. `-ln 0` is `+inf`: a candidate of probability 0 is never
    /// typical and adds nothing to `H` (llama.cpp computes `0 * -inf = NaN` there, and its sort
    /// of the scores is then undefined). Ties of the score keep the better candidate first.
    fn typical(&mut self, shape: &mut Shape) {
        self.sort(shape);
        let Some(max) = self.finite_max() else { return };
        let cap = f64::from(self.extras.typical_p);
        let total: f64 = self
            .cand
            .iter()
            .map(|c| exact_weight(c.logit, max, 1.0))
            .sum();
        self.prob.clear();
        self.prob.extend(
            self.cand
                .iter()
                .map(|c| exact_weight(c.logit, max, 1.0) / total),
        );
        let entropy: f64 = self
            .prob
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.ln())
            .sum();
        let score = |p: f64| {
            if p > 0.0 {
                (-p.ln() - entropy).abs()
            } else {
                f64::INFINITY
            }
        };
        self.order.clear();
        self.order.extend(0..self.cand.len());
        let prob = &self.prob;
        self.order
            .sort_unstable_by(|&a, &b| score(prob[a]).total_cmp(&score(prob[b])).then(a.cmp(&b)));
        let mut mass = 0.0;
        let mut keep = self.order.len();
        for (i, &at) in self.order.iter().enumerate() {
            mass += self.prob[at];
            if mass > cap {
                keep = i + 1;
                break;
            }
        }
        self.tmp.clear();
        self.tmp
            .extend(self.order[..keep].iter().map(|&at| self.cand[at]));
        std::mem::swap(&mut self.cand, &mut self.tmp);
        *shape = Shape::Unsorted;
    }

    /// Top-p (`llama_sampler_top_p_apply`): the shortest best-first prefix whose share of the
    /// softmax over all current candidates reaches `top_p` (`>=`). `top_p >= 1` changes nothing.
    fn top_p(&mut self, shape: &mut Shape) {
        let top_p = self.params.top_p;
        if top_p >= 1.0 {
            return;
        }
        self.sort(shape);
        let Some(max) = self.finite_max() else { return };
        let norm: f64 = self.cand.iter().map(|c| weight(c.logit, max, 1.0)).sum();
        let target = f64::from(top_p);
        let mut mass = 0.0;
        let mut keep = self.cand.len();
        for (i, c) in self.cand.iter().enumerate() {
            mass += weight(c.logit, max, 1.0) / norm;
            if mass >= target {
                keep = i + 1;
                break;
            }
        }
        self.cand.truncate(keep);
    }

    /// Min-p (`llama_sampler_min_p_apply`): keep the candidates whose logit is at least
    /// `max + ln(min_p)` (probability at least `min_p` times the best's); order is kept.
    fn min_p(&mut self, shape: &mut Shape) {
        let min_p = self.params.min_p;
        if min_p <= 0.0 {
            return;
        }
        self.list(shape);
        let Some(max) = self.finite_max() else { return };
        let floor = max + min_p.ln();
        self.cand.retain(|c| c.logit >= floor);
    }

    /// XTC (`llama_sample_xtc_apply`): with probability `xtc_probability` (one coin from its own
    /// stream, drawn only when XTC can act: `>= 2` candidates), take the best-first candidates
    /// whose probability is at least `xtc_threshold` and remove all of them but the last (the
    /// least likely of them). Nothing is removed when only the best is above the threshold.
    fn xtc(&mut self, shape: &mut Shape) {
        let (prob, thr) = (self.extras.xtc_probability, self.extras.xtc_threshold);
        let size = if *shape == Shape::Full {
            self.row.len()
        } else {
            self.cand.len()
        };
        if prob <= 0.0 || thr > 0.5 || size < 2 {
            return;
        }
        if self.xtc_rng.next_f64() > f64::from(prob) {
            return;
        }
        self.sort(shape);
        let Some(max) = self.finite_max() else {
            return;
        };
        let total: f64 = self.cand.iter().map(|c| weight(c.logit, max, 1.0)).sum();
        let thr = f64::from(thr);
        let mut last = 0;
        for (i, c) in self.cand.iter().enumerate() {
            if weight(c.logit, max, 1.0) / total >= thr {
                last = i;
            } else {
                break;
            }
        }
        self.cand.drain(..last);
    }

    /// Temperature (`llama_sampler_temp_ext_apply`, `llama_sampler_temp_impl`): `t <= 0` keeps
    /// only the best candidate. Else the logits are divided by `t`; with `dynatemp_range` `d > 0`
    /// (and more than one candidate) `t` is first replaced by `max(0, t - d) + (2d or t + d -
    /// max(0, t - d)) * (H / ln N)^exponent`: `H` the entropy of the softmax, `N` the candidate
    /// count (those at `-inf` too, as llama.cpp counts them). As the chain's last stage the
    /// division is left to the draw, which is how the plain path draws; the factor comes back.
    fn temperature(&mut self, shape: &mut Shape, last: bool) -> Option<f64> {
        self.list(shape);
        let mut t = self.params.temperature;
        let (range, exponent) = (self.extras.dynatemp_range, self.extras.dynatemp_exponent);
        if range > 0.0 {
            if self.cand.len() <= 1 {
                return None;
            }
            let min_t = (t - range).max(0.0);
            let max_t = t + range;
            let max_entropy = (self.cand.len() as f32).ln();
            self.sort(shape);
            let max = self.finite_max()?;
            let total: f64 = self
                .cand
                .iter()
                .map(|c| exact_weight(c.logit, max, 1.0))
                .sum();
            let entropy: f64 = self
                .cand
                .iter()
                .map(|c| exact_weight(c.logit, max, 1.0) / total)
                .filter(|&p| p > 0.0)
                .map(|p| -p * p.ln())
                .sum();
            let normalized = (entropy / f64::from(max_entropy)) as f32;
            t = min_t + (max_t - min_t) * normalized.powf(exponent);
        }
        if t <= 0.0 || t.is_nan() {
            let best = self.cand.iter().copied().min_by(best_first);
            self.cand.clear();
            self.cand.extend(best);
            *shape = Shape::Sorted;
            return None;
        }
        if last {
            return Some(1.0 / f64::from(t));
        }
        for c in &mut self.cand {
            c.logit /= t;
        }
        None
    }

    /// Mirostat (`llama_sampler_mirostat_apply`, `..._v2_apply`): the logits are divided by the
    /// temperature (`<= 0` keeps the best only), then
    /// - v2 keeps the best-first prefix whose surprise `-log2 p` is at most `mu`,
    /// - v1 keeps the `k` best, `k = (eps * 2^mu / (1 - V^-eps))^(1/s)` from `s`, the Zipf
    ///   exponent fitted to the best 99 steps of the sorted softmax, `eps = s - 1`;
    ///
    /// then draws from the softmax of what is kept and moves `mu` by `-eta * (-log2 p_drawn - tau)`,
    /// `p` being the draw's share among the kept (the renormalized one, as llama.cpp does).
    /// `mu` starts at `2 tau` and is this sampler's state: one step per call. A `k` that is not a
    /// number or below 1 keeps one candidate; llama.cpp casts it to an `int`, which for NaN or a
    /// value past `i32::MAX` is undefined and gives 1 on x86; ours keeps all for `+inf`.
    fn mirostat(&mut self, version: Mirostat) -> u32 {
        let t = self.params.temperature;
        let mut shape = Shape::Full;
        self.list(&mut shape);
        self.cand.sort_unstable_by(best_first);
        if t <= 0.0 {
            self.cand.truncate(1);
        } else {
            for c in &mut self.cand {
                c.logit /= t;
            }
        }
        let Some(max) = self.finite_max() else {
            return self.cand.first().map_or(0, |c| c.id);
        };
        let (tau, eta) = (
            f64::from(self.extras.mirostat_tau),
            f64::from(self.extras.mirostat_eta),
        );
        match version {
            Mirostat::V2 => {
                let total: f64 = self
                    .cand
                    .iter()
                    .map(|c| exact_weight(c.logit, max, 1.0))
                    .sum();
                let cut = self
                    .cand
                    .iter()
                    .position(|c| -(exact_weight(c.logit, max, 1.0) / total).log2() > self.mu)
                    .unwrap_or(self.cand.len())
                    .max(1);
                self.cand.truncate(cut);
            }
            Mirostat::V1 => {
                let total: f64 = self
                    .cand
                    .iter()
                    .map(|c| exact_weight(c.logit, max, 1.0))
                    .sum();
                let p = |i: usize| exact_weight(self.cand[i].logit, max, 1.0) / total;
                let m = 100usize;
                let (mut bi, mut sq) = (0.0f64, 0.0f64);
                for i in 0..(m - 1).min(self.cand.len().saturating_sub(1)) {
                    let ti = ((i + 2) as f64 / (i + 1) as f64).ln();
                    bi += ti * (p(i) / p(i + 1)).ln();
                    sq += ti * ti;
                }
                let s_hat = bi / sq;
                let eps = s_hat - 1.0;
                let k = ((eps * 2f64.powf(self.mu)) / (1.0 - (self.row.len() as f64).powf(-eps)))
                    .powf(1.0 / s_hat);
                let k = if k.is_nan() || k < 1.0 { 1 } else { k as usize };
                self.cand.truncate(k.max(1));
            }
            Mirostat::Off => unreachable!("a mirostat plan has a version"),
        }
        let i = self.draw_at(1.0);
        let p = self.draw_share(i);
        self.mu -= eta * (-p.log2() - tau);
        self.cand[i].id
    }
}

/// Top-n-sigma over `xs` in place, through `get` and `set` of each one's logit; whether any
/// was masked.
fn mask_sigma<T>(xs: &mut [T], get: impl Fn(&T) -> f32, set: impl Fn(&mut T, f32), n: f64) -> bool {
    if n <= 0.0 || xs.len() <= 1 {
        return false;
    }
    let mut max = f64::from(get(&xs[0]));
    let (mut sum, mut valid) = (0.0f64, 0usize);
    for x in xs.iter() {
        let l = get(x);
        if l != f32::NEG_INFINITY {
            max = max.max(f64::from(l));
            sum += f64::from(l);
            valid += 1;
        }
    }
    let mean = if valid > 0 { sum / valid as f64 } else { 0.0 };
    let acc: f64 = xs
        .iter()
        .map(&get)
        .filter(|&l| l != f32::NEG_INFINITY)
        .map(|l| (f64::from(l) - mean).powi(2))
        .sum();
    let sigma = if valid > 0 {
        (acc / valid as f64).sqrt()
    } else {
        0.0
    };
    let cut = max - n * sigma;
    let mut masked = false;
    for x in xs.iter_mut() {
        if f64::from(get(x)) < cut {
            set(x, f32::NEG_INFINITY);
            masked = true;
        }
    }
    masked
}
