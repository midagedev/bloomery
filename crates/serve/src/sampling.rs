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
use std::sync::Arc;

use sampler::{Breakers, Dry, Extras, Mirostat, Sampler as Chain, SamplerParams, Stage};

use crate::engine::{Sampler, SamplerFactory, SamplerRefused, SamplingParams, Tokenizer};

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

/// A factory of sampler-crate samplers. A parameter the chain still refuses
/// (a non-finite value) refuses the request, in the chain's own words.
#[must_use]
pub fn sampler_factory() -> SamplerFactory {
    Arc::new(|p: &SamplingParams| -> Result<Sampler, SamplerRefused> {
        let mut s = Chain::with_extras(sampler_params(p), p.extras.clone())
            .map_err(|e| SamplerRefused(e.to_string()))?;
        Ok(Box::new(move |logits: &[f32], recent: &[u32]| {
            s.sample(logits, recent)
        }))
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
    let mut best: Option<(u32, f32)> = None;
    for id in ids {
        let v = *logits.get(usize::try_from(id).ok()?)?;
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

/// The request's [`Extras`]: llama-server's defaults and clamps over `f`, DRY's breakers
/// resolved against `tok` only while DRY is on, and the newline's id only for `penalize_nl:
/// false` beside a penalty that changes a logit (`penalizes`).
///
/// Clamps as llama-server's schema (`server-schema.cpp`, commit 610149b69): `mirostat` to 0..=2,
/// `xtc_probability` and `xtc_threshold` to 0..=1; `dry_base` below 1 is its default 1.75. The
/// others keep their value, whatever it is (typical-p, top-n-sigma, dynamic temperature, tau, eta).
pub(crate) fn extras(f: Fields, tok: &dyn Tokenizer, penalizes: bool) -> Result<Extras, Refused> {
    let d = Extras::default();
    let mirostat = match f.mirostat.map_or(0, |m| m.clamp(0, 2)) {
        0 => Mirostat::Off,
        1 => Mirostat::V1,
        _ => Mirostat::V2,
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
        let strings = match &f.dry_sequence_breakers {
            Some(b) => b.clone(),
            None => DEFAULT_BREAKERS.iter().map(|s| (*s).to_owned()).collect(),
        };
        Some(Dry {
            multiplier,
            base,
            allowed_length: f
                .dry_allowed_length
                .map_or(2, |n| usize::try_from(n).unwrap_or(0)),
            penalty_last_n: last_n,
            breakers: Arc::new(resolve_breakers(tok, &strings)?),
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
        order: f.samplers,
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

/// DRY's breakers as token sequences (`get_overlapping_token_sequences` of llama.cpp): for each
/// distinct non-empty breaker string (cut to 40 bytes, backing off to the start of a UTF-8
/// character it would cut), every token whose piece holds it is a
/// one-token breaker, and every token whose piece ends in the start of it is the head of a
/// breaker whose tail is the tokenization of the rest (at most 20 tokens). One pass over the
/// vocabulary, once per request that turns DRY on: `V` pieces, each searched for each breaker
/// (`[derived]` about `V * breakers * piece length` byte compares, a few ms at `V` = 150 000).
/// A tail that would start inside a UTF-8 character cannot be tokenized through
/// [`Tokenizer::encode`], which takes text: that head is left out.
pub(crate) fn resolve_breakers(
    tok: &dyn Tokenizer,
    strings: &[String],
) -> Result<Breakers, Refused> {
    // The server schema dedupes the strings as sent (an empty one is an entry) and refuses more
    // than 64; the sampler then skips an empty one, cuts the rest to 40 bytes and dedupes again.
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
    let mut out = Breakers::none();
    // `tails[b][i]`: the tokens of what is left of breaker `b` after its first `i` bytes.
    let mut tails: Vec<BTreeMap<usize, Option<Vec<u32>>>> = vec![BTreeMap::new(); breakers.len()];
    for id in 0..u32::try_from(tok.n_vocab()).unwrap_or(u32::MAX) {
        let word = tok.piece_bytes(id);
        for (b, bytes) in breakers.iter().enumerate() {
            if word.windows(bytes.len()).any(|w| w == bytes.as_slice()) {
                out.add(id, Vec::new());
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
                    }
                }
            }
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
        let sixty_four = many[..64].to_vec();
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
            a.push(reference(&logits, &[]));
            b.push(chain(&logits, &[]));
        }
        assert_eq!(a, b);
        // The cut keeps ids within 0.3 sigma of the best, which the plain draw does not.
        let off = SamplingParams {
            extras: Extras::default(),
            ..on
        };
        let mut plain = reference_factory()(&off).unwrap_or_else(|e| panic!("{e}"));
        let c: Vec<u32> = (0..40).map(|_| plain(&logits, &[])).collect();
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
        assert_eq!([draw(&row, &[]), draw(&pruned, &[])], [0, 0]);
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
        assert_eq!(draw(&[0.0, 3.0, 1.0], &[]), 1, "the chain's argmax");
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
            (0..32).map(|_| s(&logits, &[])).collect()
        };
        let b: Vec<u32> = {
            let mut s = f(&p);
            (0..32).map(|_| s(&logits, &[])).collect()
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
        assert!((0..16).all(|_| k1(&logits, &[]) == 2));
        assert_eq!(argmax(&logits), 2);
        let mut greedy = f(&SamplingParams {
            temperature: 0.0,
            presence_penalty: 0.5,
            ..p
        });
        assert_eq!(greedy(&logits, &[]), 2);
        assert_eq!(greedy(&logits, &[2]), 1, "1.1 - 0.5 < 1.0");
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
