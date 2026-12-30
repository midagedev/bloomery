//! The server's own sampler, used until the sampler crate is plugged in through a
//! [`SamplerFactory`]. llama-server's default chain restricted to the knobs this
//! server accepts: the penalties over the last `repeat_last_n` ids of the history
//! (the prompt's tail then the generated ids, as llama-server feeds the whole
//! prompt into the sampler), then top_k, then top_p, then min_p, then temperature,
//! then a draw; temperature `<= 0` takes the best candidate after the penalties.
//! [`sampler_factory`] is that plug, every seat's: the sampler crate's chain.
//!
//! The request's fields for the samplers beyond those five ([`Fields`]) become the chain's
//! [`Extras`] here ([`extras`]): llama-server's clamps and defaults, the newline's id for
//! `penalize_nl: false`, and DRY's sequence breakers resolved against the vocabulary.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};

use sampler::{Breakers, Dry, Extras, Mirostat, Sampler as Chain, SamplerParams, Stage};

use crate::engine::{
    Sampler, SamplerDraw, SamplerFactory, SamplerRefused, SamplingParams, Tokenizer,
};

/// The factory the server uses when none is given. It takes every parameter
/// the API lets through, so it refuses none.
#[must_use]
pub fn reference_factory() -> SamplerFactory {
    let chain = sampler_factory();
    Arc::new(
        move |p: &SamplingParams| -> Result<Sampler, SamplerRefused> {
            // The samplers beyond the five, the newline's exemption and a chain order of the
            // request's own are the sampler crate's alone: this sampler has none of them.
            if p.extras != Extras::default() {
                return chain(p);
            }
            let p = p.clone();
            let mut rng = SplitMix64(p.seed);
            let mut cand: Vec<(u32, f32)> = Vec::new();
            Ok(Box::new(move |logits: &[f32], history: &[u32]| {
                sample(&p, &mut rng, &mut cand, logits, history)
            }))
        },
    )
}

/// The server's `SamplingParams` as the sampler crate's chain: the penalties
/// over the request's window, `top_k <= 0` keeps every candidate. The server
/// never builds a sampler for `temperature <= 0`: those requests take the
/// engine's argmax.
#[must_use]
pub fn sampler_params(p: &SamplingParams) -> SamplerParams {
    SamplerParams {
        temperature: p.temperature,
        top_k: u32::try_from(p.top_k).unwrap_or(0),
        top_p: p.top_p,
        // Past 1 keeps only the best candidate, as 1 does; the chain refuses it.
        min_p: p.min_p.min(1.0),
        repeat_penalty: p.repeat_penalty,
        frequency_penalty: p.frequency_penalty,
        presence_penalty: p.presence_penalty,
        repeat_last_n: p.repeat_last_n,
        seed: p.seed,
    }
}

struct ChainSampler(Chain);

impl SamplerDraw for ChainSampler {
    fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        self.0.sample(logits, history)
    }

    fn sample_best(&mut self, best: &[(u32, f32)], history: &[u32]) -> Option<u32> {
        self.0.sample_best(best, history)
    }

    fn sample_allowed(
        &mut self,
        allowed: &[(u32, f32)],
        last: (u32, f32),
        n: usize,
        history: &[u32],
    ) -> Option<u32> {
        self.0.sample_allowed(allowed, last, n, history)
    }
}

/// A factory of sampler-crate samplers. A parameter the chain still refuses
/// (a non-finite value) refuses the request, in the chain's own words.
#[must_use]
pub fn sampler_factory() -> SamplerFactory {
    Arc::new(|p: &SamplingParams| -> Result<Sampler, SamplerRefused> {
        let s = Chain::with_extras(sampler_params(p), p.extras.clone())
            .map_err(|e| SamplerRefused(e.to_string()))?;
        Ok(Box::new(ChainSampler(s)))
    })
}

/// Index of the largest logit (first of equals). NaN sorts above every number
/// under `total_cmp`, which surfaces a NaN logit instead of hiding it.
///
/// # Panics
///
/// On an empty row, which has no largest logit.
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    let n = u32::try_from(logits.len()).expect("a vocabulary fits u32");
    argmax_in(logits, 0..n).expect("a model's vocabulary is non-empty")
}

/// The largest logit among `ids`, ties to the lowest id and NaN above every
/// number, whatever order `ids` comes in: the rule [`argmax`] applies to a whole
/// row. `None` for an empty set or an id past the row.
#[must_use]
pub fn argmax_in(logits: &[f32], ids: impl IntoIterator<Item = u32>) -> Option<u32> {
    largest(logits, ids, |v| v)
}

/// [`argmax_in`] by the engine's tie rule: `-0.0` and `0.0` are one logit, theirs the lowest
/// id. A program's greedy pick, so that a row's argmax the program allows is its pick.
pub(crate) fn greedy_in(logits: &[f32], ids: impl IntoIterator<Item = u32>) -> Option<u32> {
    largest(logits, ids, |v| v + 0.0)
}

/// The id of `ids` with the largest `read` logit by `total_cmp`, the lowest of equals.
fn largest(
    logits: &[f32],
    ids: impl IntoIterator<Item = u32>,
    read: impl Fn(f32) -> f32,
) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for id in ids {
        let v = read(*logits.get(usize::try_from(id).ok()?)?);
        best = match best {
            Some((b, bv)) => match v.total_cmp(&bv) {
                std::cmp::Ordering::Greater => Some((id, v)),
                std::cmp::Ordering::Equal if id < b => Some((id, v)),
                _ => Some((b, bv)),
            },
            None => Some((id, v)),
        };
    }
    best.map(|(id, _)| id)
}

fn sample(
    p: &SamplingParams,
    rng: &mut SplitMix64,
    cand: &mut Vec<(u32, f32)>,
    logits: &[f32],
    history: &[u32],
) -> u32 {
    cand.clear();
    cand.extend(
        logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (u32::try_from(i).expect("a vocabulary fits u32"), l)),
    );
    if p.penalizes() {
        penalize(
            p,
            cand,
            &history[history.len().saturating_sub(p.repeat_last_n)..],
        );
    }
    // The engine's order: the larger logit first, equal ones (`-0` and `+0`
    // too) by id, so a row pruned to its best on the card draws the same.
    let by_logit_desc = |a: &(u32, f32), b: &(u32, f32)| {
        if a.1 == b.1 {
            a.0.cmp(&b.0)
        } else {
            b.1.total_cmp(&a.1)
        }
    };
    if p.temperature <= 0.0 {
        return cand
            .iter()
            .min_by(|a, b| by_logit_desc(a, b))
            .map_or(0, |c| c.0);
    }
    if let Ok(k) = usize::try_from(p.top_k)
        && k > 0
        && k < cand.len()
    {
        cand.select_nth_unstable_by(k - 1, by_logit_desc);
        cand.truncate(k);
    }
    cand.sort_unstable_by(by_logit_desc);
    let Some(&(first, max)) = cand.first() else {
        return 0;
    };
    // top_p and min_p act on the untempered softmax, as in llama.cpp's chain.
    let probs: Vec<f64> = cand
        .iter()
        .map(|&(_, l)| f64::from(l - max).exp())
        .collect();
    let total: f64 = probs.iter().sum();
    let mut keep = cand.len();
    if p.top_p < 1.0 {
        let mut acc = 0.0;
        for (i, pr) in probs.iter().enumerate() {
            acc += pr / total;
            if acc >= f64::from(p.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if p.min_p > 0.0 {
        // probs[0] is the maximum, exp(0) = 1.
        let floor = f64::from(p.min_p);
        keep = keep.min(probs.iter().take_while(|&&pr| pr >= floor).count().max(1));
    }
    cand.truncate(keep);
    let t = f64::from(p.temperature);
    let weights: Vec<f64> = cand
        .iter()
        .map(|&(_, l)| (f64::from(l - max) / t).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    let mut r = rng.next_f64() * sum;
    for (&(id, _), w) in cand.iter().zip(&weights) {
        if r < *w {
            return id;
        }
        r -= w;
    }
    cand.last().map_or(first, |c| c.0)
}

/// llama.cpp's penalties (`llama_sampler_penalties_apply`): a token counted
/// `k > 0` times in `window` has its logit divided by `repeat_penalty` when
/// positive and multiplied by it otherwise, then `k * frequency_penalty +
/// presence_penalty` subtracted. `cand` is indexed by id.
fn penalize(p: &SamplingParams, cand: &mut [(u32, f32)], window: &[u32]) {
    let mut count: BTreeMap<u32, u32> = BTreeMap::new();
    for &t in window {
        *count.entry(t).or_insert(0) += 1;
    }
    for (t, k) in count {
        if let Some((_, l)) = usize::try_from(t).ok().and_then(|i| cand.get_mut(i)) {
            let r = if *l <= 0.0 {
                *l * p.repeat_penalty
            } else {
                *l / p.repeat_penalty
            };
            *l = r - (k as f32 * p.frequency_penalty + p.presence_penalty);
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // 53 random mantissa bits in [0, 1).
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// What a request body says about the samplers beyond the five, read and typed by the request
/// parse (`api::sampler_fields`): `None` is a field that is absent or `null`.
#[derive(Debug, Default, Clone)]
pub(crate) struct Fields {
    pub(crate) typical_p: Option<f32>,
    pub(crate) mirostat: Option<i64>,
    pub(crate) mirostat_tau: Option<f32>,
    pub(crate) mirostat_eta: Option<f32>,
    pub(crate) dry_multiplier: Option<f32>,
    pub(crate) dry_base: Option<f32>,
    pub(crate) dry_allowed_length: Option<i64>,
    pub(crate) dry_penalty_last_n: Option<i64>,
    pub(crate) dry_sequence_breakers: Option<Vec<String>>,
    pub(crate) xtc_probability: Option<f32>,
    pub(crate) xtc_threshold: Option<f32>,
    pub(crate) top_n_sigma: Option<f32>,
    pub(crate) dynatemp_range: Option<f32>,
    pub(crate) dynatemp_exponent: Option<f32>,
    pub(crate) penalize_nl: Option<bool>,
    /// The request's `samplers`, by stage.
    pub(crate) samplers: Option<Vec<Stage>>,
}

/// A 400 for one field: `param` is the field.
#[derive(Debug)]
pub(crate) struct Refused {
    pub(crate) param: &'static str,
    pub(crate) message: String,
}

/// llama.cpp's default breakers (`common_params_sampling::dry_sequence_breakers`).
pub(crate) const DEFAULT_BREAKERS: [&str; 4] = ["\n", ":", "\"", "*"];

/// The most distinct breakers llama.cpp takes (`LLAMA_DRY_MAX_SEQ_BREAKERS`), a longer list a
/// 400 (`server-schema.cpp`), and the longest breaker and tail it keeps.
const MAX_BREAKERS: usize = 64;
const MAX_BREAKER_BYTES: usize = 40;
const MAX_TAIL_TOKENS: usize = 20;

/// The most entries one request's `samplers` may name. llama.cpp adds one sampler per entry,
/// repeats included, and the chain then runs every one of them on every token; each stage once is
/// 9 names (11 with `infill` and `adaptive_p`), so 16 leaves room for a repeat of the common ones.
/// A list at the bound costs at most 16 stage runs per token on the engine thread (`serve-engine`,
/// where every slot's draw runs): measured for 1e5 entries at V = 150k, a `xtc` entry cost 150 us
/// and a `temperature` entry 37 us per token (the g5 review's probe `p6_cost`), so 16 entries are
/// at most about 2.4 ms `[derived]`; 1e5 were seconds per token.
pub(crate) const MAX_SAMPLERS: usize = 16;

/// What a resolved breaker list may hold, and the work it may cost on every token after it.
/// `pairs` bounds the (head, tail) pairs one list resolves to: counted by script over the pieces of a
/// 151 665-token vocabulary (Qwen2.5), the default list is 3 769 of them and 26 common English words
/// 79 956; an
/// adversarial 64 that share a first byte were 2.9 million (45 000 heads of 64 tails, 267 MB, 200
/// ms) in the g5 review. `tails` bounds the tails of one head: DRY's first scan tries every tail of
/// every window token's head, so it is the factor between the 0.22 ms a token costs at the default
/// list (131k window) and the 15.4 ms the review measured for 64 tails on a head; 8 tails cost
/// about an eighth of that, 1.9 ms `[derived]`, and a real list (`<|im_start|>`, `<|im_end|>`, ...
/// share a head) holds a handful.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) pairs: usize,
    pub(crate) tails: usize,
}

pub(crate) const LIMITS: Limits = Limits {
    pairs: 131_072,
    tails: 8,
};

/// How many lists besides the default one the server keeps resolved: a client sends one list
/// (SillyTavern's) every request, so a few cover a handful of clients, and each is up to
/// `LIMITS.pairs` pairs (about 92 bytes each `[derived]`: the review's 267 MB over 2.9 million pairs) in memory.
const CACHED_LISTS: usize = 4;

/// Resolved breaker lists by the list, kept in the server's state so a request that sends a list
/// the server has seen (or none, which is llama.cpp's default list) pays for it once: the
/// resolution reads the whole vocabulary (4.7 ms for the default list, 53 ms for 64 distinct
/// entries at V = 150k, measured in the review). The default list is held for good; the others
/// are the last [`CACHED_LISTS`] used.
#[derive(Debug, Default)]
pub(crate) struct BreakerCache {
    held: Mutex<Held>,
}

#[derive(Debug, Default)]
struct Held {
    default: Option<Arc<Breakers>>,
    /// Most recently used first.
    lists: Vec<(Vec<Vec<u8>>, Arc<Breakers>)>,
}

impl BreakerCache {
    /// The breakers of `strings` (the default list when none were sent), resolved against `tok`
    /// the first time and shared after. A refused list is refused again each time it comes, and
    /// costs only the scan up to the bound it broke.
    pub(crate) fn get(
        &self,
        tok: &dyn Tokenizer,
        strings: Option<&[String]>,
    ) -> Result<Arc<Breakers>, Refused> {
        self.get_within(tok, strings, LIMITS)
    }

    fn get_within(
        &self,
        tok: &dyn Tokenizer,
        strings: Option<&[String]>,
        limits: Limits,
    ) -> Result<Arc<Breakers>, Refused> {
        let defaults: Vec<String>;
        let (list, is_default) = match strings {
            Some(b) => (breaker_list(b)?, false),
            None => {
                defaults = DEFAULT_BREAKERS.iter().map(|s| (*s).to_owned()).collect();
                (breaker_list(&defaults)?, true)
            }
        };
        {
            let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
            if is_default {
                if let Some(b) = &held.default {
                    return Ok(Arc::clone(b));
                }
            } else if let Some(at) = held.lists.iter().position(|(k, _)| *k == list) {
                let hit = held.lists.remove(at);
                let b = Arc::clone(&hit.1);
                held.lists.insert(0, hit);
                return Ok(b);
            }
        }
        // Resolved outside the lock: a vocabulary scan must not hold up the other requests, and
        // two requests that miss together resolve the same list twice, once.
        let resolved = Arc::new(resolve_list(tok, &list, limits)?);
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        if is_default {
            held.default = Some(Arc::clone(&resolved));
        } else {
            held.lists.retain(|(k, _)| *k != list);
            held.lists.insert(0, (list, Arc::clone(&resolved)));
            held.lists.truncate(CACHED_LISTS);
        }
        Ok(resolved)
    }
}

/// The request's [`Extras`]: the server's defaults `d` (llama-server's, or the ones a model file's
/// sampling keys set, [`crate::defaults`]) and the clamps over `f`, DRY's breakers
/// resolved against `tok` only while DRY is on, and the newline's id only for `penalize_nl:
/// false` beside a penalty that changes a logit (`penalizes`).
///
/// Clamps as llama-server's schema (`server-schema.cpp`, commit 610149b69): `mirostat` to 0..=2,
/// `xtc_probability` and `xtc_threshold` to 0..=1; `dry_base` below 1 is its default 1.75. The
/// others keep their value, whatever it is (typical-p, top-n-sigma, dynamic temperature, tau, eta).
pub(crate) fn extras(
    f: Fields,
    tok: &dyn Tokenizer,
    cache: &BreakerCache,
    penalizes: bool,
    d: &Extras,
) -> Result<Extras, Refused> {
    let mirostat = match f.mirostat.map(|m| m.clamp(0, 2)) {
        None => d.mirostat,
        Some(0) => Mirostat::Off,
        Some(1) => Mirostat::V1,
        Some(_) => Mirostat::V2,
    };
    let multiplier = f.dry_multiplier.unwrap_or(0.0);
    let base = match f.dry_base {
        Some(b) if b >= 1.0 => b,
        _ => 1.75,
    };
    let last_n = f
        .dry_penalty_last_n
        .map_or(64, |n| usize::try_from(n).unwrap_or(0));
    let dry = if multiplier != 0.0 && last_n > 0 && mirostat == Mirostat::Off {
        Some(Dry {
            multiplier,
            base,
            allowed_length: f
                .dry_allowed_length
                .map_or(2, |n| usize::try_from(n).unwrap_or(0)),
            penalty_last_n: last_n,
            breakers: cache.get(tok, f.dry_sequence_breakers.as_deref())?,
        })
    } else {
        None
    };
    let penalty_exempt = match f.penalize_nl {
        Some(false) if penalizes => Some(newline_id(tok).ok_or_else(|| {
            Refused {
                param: "penalize_nl",
                message: "penalize_nl false needs the vocabulary's newline token (the one token \
                      of the single byte 0x0A), and this vocabulary has none"
                    .to_owned(),
            }
        })?),
        _ => None,
    };
    Ok(Extras {
        typical_p: f.typical_p.unwrap_or(d.typical_p),
        top_n_sigma: f.top_n_sigma.unwrap_or(d.top_n_sigma),
        xtc_probability: f
            .xtc_probability
            .map_or(d.xtc_probability, |p| p.clamp(0.0, 1.0)),
        xtc_threshold: f
            .xtc_threshold
            .map_or(d.xtc_threshold, |t| t.clamp(0.0, 1.0)),
        dynatemp_range: f.dynatemp_range.unwrap_or(d.dynatemp_range),
        dynatemp_exponent: f.dynatemp_exponent.unwrap_or(d.dynatemp_exponent),
        mirostat,
        mirostat_tau: f.mirostat_tau.unwrap_or(d.mirostat_tau),
        mirostat_eta: f.mirostat_eta.unwrap_or(d.mirostat_eta),
        dry,
        penalty_exempt,
        order: f.samplers.or_else(|| d.order.clone()),
    })
}

/// The id `penalize_nl: false` exempts: the one token of the single byte `\n`, which is what
/// llama.cpp's `linefeed_id` is (the byte token of SPM vocabularies, `Ċ` of byte-level BPE).
/// Tokens that hold a newline among other bytes (`\n\n`, `.\n`) stay penalized, as there. The id
/// is the tokenizer's own for the text `"\n"` when that is one token whose piece is the newline
/// byte; else the lowest id whose piece is exactly that byte.
pub(crate) fn newline_id(tok: &dyn Tokenizer) -> Option<u32> {
    let is_newline = |id: u32| tok.piece_bytes(id).as_ref() == b"\n";
    if let [id] = tok.encode("\n")[..]
        && is_newline(id)
    {
        return Some(id);
    }
    (0..u32::try_from(tok.n_vocab()).ok()?).find(|&id| is_newline(id))
}

/// The breaker strings of a request as the sampler keeps them: the schema dedupes the strings as
/// sent (an empty one is an entry) and refuses more than 64; the sampler then skips an empty one,
/// cuts the rest to 40 bytes (backing off to the start of a UTF-8 character it would cut) and
/// dedupes again. The list is also the key of [`BreakerCache`].
fn breaker_list(strings: &[String]) -> Result<Vec<Vec<u8>>, Refused> {
    let mut distinct = BTreeSet::new();
    for s in strings {
        distinct.insert(s.as_str());
    }
    if distinct.len() > MAX_BREAKERS {
        return Err(Refused {
            param: "dry_sequence_breakers",
            message: format!(
                "dry_sequence_breakers must contain at most {MAX_BREAKERS} distinct entries, as llama-server takes it, not {}",
                distinct.len()
            ),
        });
    }
    let mut seen = BTreeSet::new();
    let mut breakers: Vec<Vec<u8>> = Vec::new();
    for s in strings {
        if s.is_empty() {
            continue;
        }
        let mut cut = s.len().min(MAX_BREAKER_BYTES);
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        let b = &s.as_bytes()[..cut];
        if seen.insert(b.to_vec()) {
            breakers.push(b.to_vec());
        }
    }
    Ok(breakers)
}

/// DRY's breakers as token sequences (`get_overlapping_token_sequences` of llama.cpp): for each
/// distinct non-empty breaker string (cut to 40 bytes, backing off to the start of a UTF-8
/// character it would cut), every token whose piece holds it is a
/// one-token breaker, and every token whose piece ends in the start of it is the head of a
/// breaker whose tail is the tokenization of the rest (at most 20 tokens). One pass over the
/// vocabulary, once per list ([`BreakerCache`]): `V` pieces, each searched for each breaker
/// (4.7 ms for the default list and 53 ms for 64 distinct entries at `V` = 150 000, measured in
/// the g5 review). A tail that would start inside a UTF-8 character cannot be tokenized through
/// [`Tokenizer::encode`], which takes text: that head is left out. A list that resolves past
/// [`LIMITS`] is a named refusal, and the scan stops where it passes them.
#[cfg(test)]
pub(crate) fn resolve_breakers(
    tok: &dyn Tokenizer,
    strings: &[String],
) -> Result<Breakers, Refused> {
    resolve_list(tok, &breaker_list(strings)?, LIMITS)
}

fn resolve_list(
    tok: &dyn Tokenizer,
    breakers: &[Vec<u8>],
    limits: Limits,
) -> Result<Breakers, Refused> {
    let too_big = |what: String| Refused {
        param: "dry_sequence_breakers",
        message: format!(
            "dry_sequence_breakers resolve to {what} in this vocabulary: DRY would scan them on \
             every token, so this server takes lists of at most {} (head, tail) pairs and {} \
             tails to a head; send fewer or longer breakers",
            limits.pairs, limits.tails
        ),
    };
    let mut out = Breakers::none();
    let mut pairs = 0usize;
    // `tails[b][i]`: the tokens of what is left of breaker `b` after its first `i` bytes.
    let mut tails: Vec<BTreeMap<usize, Option<Vec<u32>>>> = vec![BTreeMap::new(); breakers.len()];
    for id in 0..u32::try_from(tok.n_vocab()).unwrap_or(u32::MAX) {
        let word = tok.piece_bytes(id);
        for (b, bytes) in breakers.iter().enumerate() {
            if word.windows(bytes.len()).any(|w| w == bytes.as_slice()) {
                out.add(id, Vec::new());
                pairs += 1;
                continue;
            }
            for (pos, _) in word.iter().enumerate().filter(|&(_, &c)| c == bytes[0]) {
                // The word ends inside the breaker: how much of it matches from here.
                let matched = word[pos..]
                    .iter()
                    .zip(bytes)
                    .take_while(|(a, b)| a == b)
                    .count();
                if pos + matched == word.len() && matched < bytes.len() {
                    let tail = tails[b].entry(matched).or_insert_with(|| {
                        let rest = std::str::from_utf8(&bytes[matched..]).ok()?;
                        let mut t = tok.encode(rest);
                        t.truncate(MAX_TAIL_TOKENS);
                        Some(t)
                    });
                    if let Some(t) = tail {
                        out.add(id, t.clone());
                        pairs += 1;
                        if out.tails(id).len() > limits.tails {
                            return Err(too_big(format!(
                                "more than {} tails on the token {id}",
                                limits.tails
                            )));
                        }
                    }
                }
            }
        }
        if pairs > limits.pairs {
            return Err(too_big(format!("more than {} pairs", limits.pairs)));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::mock::MockTokenizer;

    /// The mock vocabulary's first byte token: the six specials come first.
    const BYTE0: u32 = 6;

    fn fields() -> Fields {
        Fields::default()
    }

    /// [`super::extras`] over a cache of its own, which every test but the cache's takes as new.
    fn extras(f: Fields, tok: &dyn Tokenizer, penalizes: bool) -> Result<Extras, Refused> {
        super::extras(
            f,
            tok,
            &BreakerCache::default(),
            penalizes,
            &Extras::default(),
        )
    }

    /// A vocabulary whose pieces are the mock's but for the newline, which it lacks.
    struct NoNewline(MockTokenizer);

    impl Tokenizer for NoNewline {
        fn encode(&self, text: &str) -> Vec<u32> {
            self.0.encode(text)
        }
        fn guard<'a>(&self, text: &'a str, mark: &str) -> std::borrow::Cow<'a, str> {
            self.0.guard(text, mark)
        }
        fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
            self.0.encode_marked(text, mark)
        }
        fn decode(&self, ids: &[u32]) -> String {
            self.0.decode(ids)
        }
        fn piece_bytes(&self, id: u32) -> std::borrow::Cow<'_, [u8]> {
            if id == BYTE0 + 10 {
                return std::borrow::Cow::Borrowed(b"\r");
            }
            self.0.piece_bytes(id)
        }
        fn decoder(&self) -> Box<dyn crate::engine::Decoder> {
            self.0.decoder()
        }
        fn bos(&self) -> Option<u32> {
            self.0.bos()
        }
        fn eos(&self) -> u32 {
            self.0.eos()
        }
        fn add_bos(&self) -> bool {
            self.0.add_bos()
        }
        fn n_vocab(&self) -> usize {
            self.0.n_vocab()
        }
    }

    /// A vocabulary that counts how many pieces its resolutions read.
    struct Reads(MockTokenizer, std::sync::atomic::AtomicUsize);

    impl Reads {
        fn new() -> Self {
            Self(MockTokenizer, std::sync::atomic::AtomicUsize::new(0))
        }
        fn reads(&self) -> usize {
            self.1.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl Tokenizer for Reads {
        fn encode(&self, text: &str) -> Vec<u32> {
            self.0.encode(text)
        }
        fn guard<'a>(&self, text: &'a str, mark: &str) -> std::borrow::Cow<'a, str> {
            self.0.guard(text, mark)
        }
        fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
            self.0.encode_marked(text, mark)
        }
        fn decode(&self, ids: &[u32]) -> String {
            self.0.decode(ids)
        }
        fn piece_bytes(&self, id: u32) -> std::borrow::Cow<'_, [u8]> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.0.piece_bytes(id)
        }
        fn decoder(&self) -> Box<dyn crate::engine::Decoder> {
            self.0.decoder()
        }
        fn bos(&self) -> Option<u32> {
            self.0.bos()
        }
        fn eos(&self) -> u32 {
            self.0.eos()
        }
        fn add_bos(&self) -> bool {
            self.0.add_bos()
        }
        fn n_vocab(&self) -> usize {
            self.0.n_vocab()
        }
    }

    fn list(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_owned()).collect()
    }

    /// A list the server has seen resolves once: the second request that sends it, or none (the
    /// default list), reads no piece of the vocabulary and shares the first one's `Arc`; a list
    /// that is the same strings in the same order is the same list, a different one is another
    /// resolution, and the cache keeps the last few besides the default.
    #[test]
    fn a_breaker_list_is_resolved_once_and_shared() {
        let tok = Reads::new();
        let cache = BreakerCache::default();
        let n = tok.n_vocab();
        let a = cache
            .get(&tok, None)
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(tok.reads(), n, "the default list read the vocabulary once");
        for _ in 0..3 {
            let again = cache
                .get(&tok, None)
                .unwrap_or_else(|e| panic!("{}", e.message));
            assert!(Arc::ptr_eq(&a, &again));
        }
        assert_eq!(tok.reads(), n, "the default list is resolved once");
        // The default list sent as strings is the default list.
        let sent = list(&DEFAULT_BREAKERS);
        let b = cache
            .get(&tok, Some(&sent))
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert!(Arc::ptr_eq(&a, &b) || *a == *b);
        let custom = list(&["ab", "</think>"]);
        let c = cache
            .get(&tok, Some(&custom))
            .unwrap_or_else(|e| panic!("{}", e.message));
        let before = tok.reads();
        let c2 = cache
            .get(&tok, Some(&custom))
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(tok.reads(), before, "a list seen before reads nothing");
        assert!(Arc::ptr_eq(&c, &c2));
        // Strings that normalize to the same list (an empty entry, a repeat) are the same list.
        let same = list(&["ab", "", "</think>", "ab"]);
        let c3 = cache
            .get(&tok, Some(&same))
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert!(Arc::ptr_eq(&c, &c3));
        assert_eq!(tok.reads(), before);
        // Past the cache's size the oldest list goes and is resolved again; the default stays.
        for i in 0..CACHED_LISTS {
            let other = list(&[&format!("w{i}")]);
            let _ = cache
                .get(&tok, Some(&other))
                .unwrap_or_else(|e| panic!("{}", e.message));
        }
        let before = tok.reads();
        let _ = cache
            .get(&tok, Some(&custom))
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(tok.reads(), before + n, "the oldest list was dropped");
        let d = cache
            .get(&tok, None)
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert!(Arc::ptr_eq(&a, &d), "the default list stays");
        assert_eq!(tok.reads(), before + n);
    }

    /// A list that resolves to more than the bound is a named refusal, the scan stops where it
    /// passes it, and the refusal is not remembered as a list.
    #[test]
    fn a_list_that_resolves_too_big_is_refused_by_name_and_stops_early() {
        let tok = Reads::new();
        let n = tok.n_vocab();
        // Every mock byte token holds one of these single bytes: 2 pairs a token at least.
        let wide = list(&["a", "b", "c", "d", "e", "f", "g", "h"]);
        let list_of = breaker_list(&wide).expect("distinct");
        let limits = Limits { pairs: 5, tails: 8 };
        let Err(e) = resolve_list(&tok, &list_of, limits) else {
            panic!("a list of 8 single bytes was taken at 5 pairs");
        };
        assert_eq!(e.param, "dry_sequence_breakers");
        assert!(e.message.contains("more than 5 pairs"), "{}", e.message);
        assert!(
            tok.reads() < n,
            "the scan stopped at {} of {n} pieces",
            tok.reads()
        );
        // A head with more tails than the bound: nine breakers `q0`..`q8` give the token `q` nine.
        let heads: Vec<String> = (0..9).map(|i| format!("q{i}")).collect();
        let tok = Reads::new();
        let cache = BreakerCache::default();
        let Err(e) = cache.get_within(&tok, Some(&heads), LIMITS) else {
            panic!("nine tails on one head were taken");
        };
        assert!(
            e.message.contains("more than 8 tails on the token"),
            "{}",
            e.message
        );
        assert!(e.message.contains("(head, tail) pairs"), "{}", e.message);
        // Eight are taken, and a refused list is not cached: the same list is read again.
        let eight = &heads[..8];
        assert!(cache.get_within(&tok, Some(eight), LIMITS).is_ok());
        let before = tok.reads();
        assert!(cache.get_within(&tok, Some(&heads), LIMITS).is_err());
        assert!(tok.reads() > before, "a refused list was read again");
    }

    /// The bounds are chosen above what the default list and a real list resolve to: counted by
    /// script over a 151 665-token vocabulary the default list is 3 769 pairs and 26 common words
    /// 79 956, and a head holds a handful of tails.
    #[test]
    fn the_limits_hold_what_a_real_list_resolves_to() {
        const {
            assert!(LIMITS.pairs > 79_956 && LIMITS.pairs <= 2 * 79_956);
            assert!(LIMITS.tails >= 4 && LIMITS.tails <= 16);
        }
        let tok = MockTokenizer;
        let b = resolve_breakers(&tok, &list(&DEFAULT_BREAKERS))
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert!(b.is_single(BYTE0 + 10));
    }

    /// Every field absent is every sampler off, as a request that sets none: the one value the
    /// factory's reference path and the plain chain are told apart by.
    #[test]
    fn a_request_that_sets_none_of_the_fields_has_every_sampler_off() {
        let x = extras(fields(), &MockTokenizer, true).unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(x, Extras::default());
        assert!(!x.any_on());
    }

    /// llama-server's schema clamps: mirostat to 0..=2, XTC to 0..=1, a DRY base below 1 is its
    /// default 1.75; the other values stay as sent.
    #[test]
    fn the_schemas_clamps_and_defaults_apply() {
        let x = extras(
            Fields {
                mirostat: Some(9),
                xtc_probability: Some(2.0),
                xtc_threshold: Some(-1.0),
                typical_p: Some(7.0),
                top_n_sigma: Some(0.0),
                dynatemp_range: Some(-2.0),
                dry_multiplier: Some(0.5),
                dry_base: Some(0.5),
                ..fields()
            },
            &MockTokenizer,
            false,
        )
        .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(x.mirostat, Mirostat::V2);
        assert_eq!((x.xtc_probability, x.xtc_threshold), (1.0, 0.0));
        assert_eq!(
            (x.typical_p, x.top_n_sigma, x.dynatemp_range),
            (7.0, 0.0, -2.0)
        );
        // Mirostat turns DRY off, as the chain it replaces does.
        assert!(x.dry.is_none());
        let dry = extras(
            Fields {
                dry_multiplier: Some(0.5),
                dry_base: Some(0.5),
                ..fields()
            },
            &MockTokenizer,
            false,
        )
        .unwrap_or_else(|e| panic!("{}", e.message))
        .dry
        .expect("DRY is on");
        assert_eq!(
            (
                dry.multiplier,
                dry.base,
                dry.allowed_length,
                dry.penalty_last_n
            ),
            (0.5, 1.75, 2, 64)
        );
        for off in [
            Fields {
                dry_multiplier: Some(0.0),
                ..fields()
            },
            Fields {
                dry_multiplier: Some(0.5),
                dry_penalty_last_n: Some(0),
                ..fields()
            },
        ] {
            let x = extras(off, &MockTokenizer, false).unwrap_or_else(|e| panic!("{}", e.message));
            assert!(x.dry.is_none());
        }
    }

    /// A breaker a token holds whole is a one-token breaker; a token that ends in the start of it
    /// heads a sequence whose tail is the tokenization of the rest; a special token that spells
    /// the breaker is one too.
    #[test]
    fn breakers_resolve_to_one_token_and_head_and_tail_sequences() {
        let tok = MockTokenizer;
        let b = resolve_breakers(
            &tok,
            &["ab".to_owned(), "</think>".to_owned(), "\n".to_owned()],
        )
        .unwrap_or_else(|e| panic!("{}", e.message));
        let a = BYTE0 + u32::from(b'a');
        let bb = BYTE0 + u32::from(b'b');
        assert!(!b.is_single(a), "`a` alone is not a breaker");
        assert_eq!(b.tails(a), &[vec![bb]]);
        assert!(b.is_single(5), "the `</think>` token is a breaker whole");
        assert!(b.is_single(BYTE0 + 10), "the newline byte token");
        // `<` heads `</think>`: its tail is the seven bytes of `/think>`.
        let lt = BYTE0 + u32::from(b'<');
        let tail: Vec<u32> = "/think>".bytes().map(|c| BYTE0 + u32::from(c)).collect();
        assert_eq!(b.tails(lt), &[tail]);
        // A token that is no part of any breaker heads nothing.
        assert!(b.tails(BYTE0 + u32::from(b'z')).is_empty());
    }

    /// Empty strings are skipped, a repeat counts once, a breaker is cut to 40 bytes, and the
    /// schema's cap of 64 distinct entries is a named refusal.
    #[test]
    fn breakers_are_deduped_cut_and_capped() {
        let tok = MockTokenizer;
        let none =
            resolve_breakers(&tok, &[String::new()]).unwrap_or_else(|e| panic!("{}", e.message));
        assert!(none.is_empty());
        let once = resolve_breakers(&tok, &["x".to_owned(), "x".to_owned()])
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(once.tails(BYTE0 + u32::from(b'x')).len(), 1);
        // 41 bytes: the cut breaker is 40 `q`, which no mock token holds and whose first-token
        // head has the 39 that remain as a tail of the 20 the cap keeps.
        let long = "q".repeat(41);
        let cut = resolve_breakers(&tok, &[long]).unwrap_or_else(|e| panic!("{}", e.message));
        let q = BYTE0 + u32::from(b'q');
        assert_eq!(cut.tails(q).len(), 1);
        assert_eq!(cut.tails(q)[0].len(), 20);
        let many: Vec<String> = (0..65).map(|i| format!("w{i}")).collect();
        let Err(e) = resolve_breakers(&tok, &many) else {
            panic!("65 distinct breakers were taken");
        };
        assert_eq!(e.param, "dry_sequence_breakers");
        assert!(e.message.contains("at most 64"), "{}", e.message);
        // 64 distinct entries are the schema's most; these share no head (a head takes 8 tails).
        let sixty_four: Vec<String> = (0..64u8)
            .map(|i| char::from(b'!' + i).to_string())
            .collect();
        assert!(resolve_breakers(&tok, &sixty_four).is_ok());
    }

    /// The newline `penalize_nl` false exempts is the one token of the byte 0x0A; a vocabulary
    /// without it is a named refusal, and only while a penalty is on.
    #[test]
    fn the_newline_is_the_one_token_of_that_byte() {
        assert_eq!(newline_id(&MockTokenizer), Some(BYTE0 + 10));
        assert_eq!(newline_id(&NoNewline(MockTokenizer)), None);
        let asked = Fields {
            penalize_nl: Some(false),
            ..fields()
        };
        let x =
            extras(asked.clone(), &MockTokenizer, true).unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(x.penalty_exempt, Some(BYTE0 + 10));
        // No penalty: nothing to be exempt from.
        let x = extras(asked.clone(), &MockTokenizer, false)
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(x.penalty_exempt, None);
        let Err(e) = extras(asked, &NoNewline(MockTokenizer), true) else {
            panic!("a vocabulary with no newline took penalize_nl false");
        };
        assert_eq!(e.param, "penalize_nl");
        // `true` asks for what the penalties do.
        let x = extras(
            Fields {
                penalize_nl: Some(true),
                ..fields()
            },
            &NoNewline(MockTokenizer),
            true,
        )
        .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(x.penalty_exempt, None);
    }

    /// The reference factory (the mock servers' default) hands the new samplers to the chain
    /// instead of drawing without them: a request with one on draws what the chain draws.
    #[test]
    fn the_reference_factory_hands_the_new_samplers_to_the_chain() {
        let logits: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.4).collect();
        let on = SamplingParams {
            temperature: 1.0,
            seed: 5,
            extras: Extras {
                top_n_sigma: 0.3,
                ..Extras::default()
            },
            ..SamplingParams::default()
        };
        let (mut reference, mut chain) = (
            reference_factory()(&on).unwrap_or_else(|e| panic!("{e}")),
            sampler_factory()(&on).unwrap_or_else(|e| panic!("{e}")),
        );
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for _ in 0..40 {
            a.push(reference.sample(&logits, &[]));
            b.push(chain.sample(&logits, &[]));
        }
        assert_eq!(a, b);
        // The cut keeps ids within 0.3 sigma of the best, which the plain draw does not.
        let off = SamplingParams {
            extras: Extras::default(),
            ..on
        };
        let mut plain = reference_factory()(&off).unwrap_or_else(|e| panic!("{e}"));
        let c: Vec<u32> = (0..40).map(|_| plain.sample(&logits, &[])).collect();
        assert_ne!(a, c, "top_n_sigma 0.3 moved no draw");
    }

    /// The reference sampler ties `-0` and `+0` by id, as the engine and the
    /// card's best read do: a row of `-0` before a `+0` draws the same id
    /// whole as pruned to its best 64.
    #[test]
    fn the_reference_sampler_ties_zeros_by_id() {
        let p = SamplingParams {
            top_k: 1,
            temperature: 1.0,
            ..SamplingParams::default()
        };
        let mut row = vec![-1.0f32; 100];
        row[..64].fill(-0.0);
        row[64] = 0.0;
        let mut pruned = row.clone();
        pruned[64..].fill(f32::NEG_INFINITY);
        let mut draw = reference_factory()(&p).unwrap_or_else(|e| panic!("refused: {e}"));
        assert_eq!([draw.sample(&row, &[]), draw.sample(&pruned, &[])], [0, 0]);
    }

    /// The factory's sampler is the sampler crate's chain over the request's
    /// parameters, and a parameter the chain refuses (a non-finite
    /// temperature) is the request's refusal in the chain's own words: no
    /// sampler that draws something else stands in for it.
    #[test]
    fn the_sampler_factory_refuses_what_the_chain_refuses() {
        use crate::engine::SamplingParams;
        let factory = super::sampler_factory();
        let greedy = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..SamplingParams::default()
        };
        let mut draw = factory(&greedy).unwrap_or_else(|e| panic!("refused: {e}"));
        assert_eq!(draw.sample(&[0.0, 3.0, 1.0], &[]), 1, "the chain's argmax");
        assert_eq!(
            draw.sample_best(&[(1, 3.0), (2, 1.0), (0, 0.0)], &[]),
            Some(1),
            "ChainSampler supports direct best-pairs sampling"
        );
        let Err(refused) = factory(&SamplingParams {
            temperature: f32::NAN,
            ..greedy
        }) else {
            panic!("a NaN temperature built a sampler");
        };
        assert!(
            refused.0.contains("temperature") && refused.0.contains("a finite number"),
            "{refused}"
        );
    }

    #[test]
    fn same_seed_same_draws_and_greedy_limit() {
        let logits = [0.0f32, 1.0, 1.1, 0.9, -3.0];
        let p = SamplingParams {
            temperature: 1.5,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 7,
            ..SamplingParams::default()
        };
        let factory = reference_factory();
        let f = |p: &SamplingParams| factory(p).expect("the reference refuses none");
        let a: Vec<u32> = {
            let mut s = f(&p);
            (0..32).map(|_| s.sample(&logits, &[])).collect()
        };
        let b: Vec<u32> = {
            let mut s = f(&p);
            (0..32).map(|_| s.sample(&logits, &[])).collect()
        };
        assert_eq!(a, b);
        assert!(
            a.iter().any(|&x| x != a[0]),
            "temperature 1.5 should vary: {a:?}"
        );
        let mut k1 = f(&SamplingParams {
            top_k: 1,
            ..p.clone()
        });
        assert!((0..16).all(|_| k1.sample(&logits, &[]) == 2));
        assert_eq!(argmax(&logits), 2);
        let mut greedy = f(&SamplingParams {
            temperature: 0.0,
            presence_penalty: 0.5,
            ..p
        });
        assert_eq!(greedy.sample(&logits, &[]), 2);
        assert_eq!(greedy.sample(&logits, &[2]), 1, "1.1 - 0.5 < 1.0");
    }

    /// Ties go to the lowest id, NaN is above every number, and `-0.0` is
    /// below `0.0`: the order of `total_cmp`, the same over a whole row and
    /// over a subset.
    #[test]
    fn argmax_follows_the_total_order() {
        let nan = f32::NAN;
        let neg_nan = f32::from_bits(0xFFC0_0000);
        let rows: [(&[f32], u32); 10] = [
            (&[1.0, 3.0, 3.0], 1),
            (&[3.0, 3.0, 1.0], 0),
            (&[nan, 1.0], 0),
            (&[1.0, nan], 1),
            (&[nan, nan], 0),
            (&[0.0, -0.0], 0),
            (&[-0.0, 0.0], 1),
            (&[neg_nan, f32::NEG_INFINITY], 1),
            (&[f32::NEG_INFINITY; 3], 0),
            (&[5.0], 0),
        ];
        for (row, want) in rows {
            assert_eq!(argmax(row), want, "{row:?}");
            let n = u32::try_from(row.len()).expect("a short row");
            assert_eq!(argmax_in(row, 0..n), Some(want), "{row:?}");
            assert_eq!(argmax_in(row, (0..n).rev()), Some(want), "{row:?}");
        }
    }

    /// An empty row has no largest logit: a named panic, not an id.
    #[test]
    #[should_panic(expected = "a model's vocabulary is non-empty")]
    fn argmax_of_an_empty_row_is_a_named_panic() {
        let _ = argmax(&[]);
    }
}
