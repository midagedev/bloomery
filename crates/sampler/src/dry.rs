//! DRY ("don't repeat yourself"): a token that would extend a repeat of the recent history by
//! more than `allowed_length` tokens has its logit lowered by `multiplier * base^(length -
//! allowed_length)`. Semantics are llama.cpp's `llama_sampler_dry_apply` (4 steps: restart
//! sequences cap the repeat length, a Z-function over the reversed window finds each earlier
//! occurrence of the window's suffix, the longest repeat per following token is kept, then the
//! penalty is applied unless the token is a one-token sequence breaker); the code is ours.
//!
//! Per token the cost is O(n) in `n = min(history, dry_penalty_last_n)`: one scan for breakers
//! (a hash lookup per token), one Z-function pass, one sort of at most `n` pairs. Nothing is
//! allocated once the scratch has grown to `n`.

use crate::extras::Dry;

/// What [`penalties`] reuses between calls.
#[derive(Debug, Clone, Default)]
pub(crate) struct Scratch {
    /// `z[k]`: how many latest tokens of the window also end `k` tokens earlier.
    z: Vec<usize>,
    /// `(token, longest repeat before it)` for every occurrence that reaches `allowed_length`.
    reach: Vec<(u32, usize)>,
    /// The result: `(token, penalty)`, one per token, ascending by token.
    out: Vec<(u32, f32)>,
}

/// The penalties DRY puts on the next token, given the history `recent` (oldest first): empty
/// while DRY is off, the window is not longer than `allowed_length`, or a breaker leaves no
/// repeat long enough.
pub(crate) fn penalties<'a>(d: &Dry, recent: &[u32], s: &'a mut Scratch) -> &'a [(u32, f32)] {
    s.out.clear();
    if !d.on() {
        return &s.out;
    }
    let n = recent.len().min(d.penalty_last_n);
    if n <= d.allowed_length {
        return &s.out;
    }
    let w = &recent[recent.len() - n..];
    // The window read from its end: `r(0)` is the latest token.
    let r = |i: usize| w[n - 1 - i];

    // Step 1: a restart sequence limits the repeat to the tokens after it. The latest breaker
    // wins; the longest tail that matches at that head counts. A head at distance `i` from the
    // end has `i` tokens after it, so a tail longer than that cannot match.
    let mut limit = n;
    for i in 0..n {
        let tails = d.breakers.tails(r(i));
        let mut longest: Option<usize> = None;
        for tail in tails {
            let len = tail.len();
            if len <= i
                && longest.is_none_or(|l| len > l)
                && tail.iter().enumerate().all(|(o, &t)| t == r(i - o - 1))
            {
                longest = Some(len);
            }
        }
        if let Some(len) = longest {
            limit = i - len;
            break;
        }
    }
    if limit < d.allowed_length {
        return &s.out;
    }

    // Step 2: the Z-function of the reversed window, `z[k] = lcp(r(0..), r(k..))`.
    s.z.clear();
    s.z.resize(n, 0);
    let (mut l, mut rt) = (0usize, 0usize);
    for k in 1..n {
        let mut zk = if k < rt { (rt - k).min(s.z[k - l]) } else { 0 };
        while k + zk < n && r(zk) == r(k + zk) {
            zk += 1;
        }
        if k + zk > rt {
            l = k;
            rt = k + zk;
        }
        s.z[k] = zk;
    }

    // Step 3: the occurrence `k` tokens back, if its repeat (cut at the limit) reaches
    // `allowed_length`, is followed by the token `r(k - 1)`, which would extend it.
    s.reach.clear();
    for k in 1..n {
        let len = s.z[k].min(limit);
        if len >= d.allowed_length {
            s.reach.push((r(k - 1), len));
        }
    }
    s.reach.sort_unstable();

    // Step 4: the longest repeat per token, as a penalty, unless the token breaks sequences alone.
    // The exponent is cut where `base^exponent` would overflow an `f32`.
    let max_exponent = if d.base > 1.000_001 {
        (88.722_84_f32 / d.base.ln()) as i32
    } else {
        0
    };
    let mut at = 0;
    while at < s.reach.len() {
        let token = s.reach[at].0;
        let mut longest = 0;
        while at < s.reach.len() && s.reach[at].0 == token {
            longest = s.reach[at].1;
            at += 1;
        }
        if d.breakers.is_single(token) {
            continue;
        }
        let mut exponent = i32::try_from(longest - d.allowed_length).unwrap_or(i32::MAX);
        if max_exponent > 0 {
            exponent = exponent.min(max_exponent);
        }
        let penalty = f64::from(d.multiplier) * f64::from(d.base).powi(exponent);
        s.out.push((token, penalty as f32));
    }
    &s.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extras::Breakers;
    use std::sync::Arc;

    fn dry(multiplier: f32, base: f32, allowed: usize, last_n: usize, b: Breakers) -> Dry {
        Dry {
            multiplier,
            base,
            allowed_length: allowed,
            penalty_last_n: last_n,
            breakers: Arc::new(b),
        }
    }

    fn run(d: &Dry, history: &[u32]) -> Vec<(u32, f32)> {
        penalties(d, history, &mut Scratch::default()).to_vec()
    }

    /// The same penalties from the definition, with no Z-function: for each earlier position the
    /// window's suffix is compared with the text that ends there, token by token, to the limit.
    fn naive(d: &Dry, history: &[u32]) -> Vec<(u32, f32)> {
        let n = history.len().min(d.penalty_last_n);
        if !d.on() || n <= d.allowed_length {
            return Vec::new();
        }
        let w = &history[history.len() - n..];
        let mut limit = n;
        'scan: for i in 0..n {
            let head = w[n - 1 - i];
            let mut longest: Option<usize> = None;
            for tail in d.breakers.tails(head) {
                let fits =
                    tail.len() <= i && (0..tail.len()).all(|o| tail[o] == w[n - 1 - (i - o - 1)]);
                if fits && longest.is_none_or(|l| tail.len() > l) {
                    longest = Some(tail.len());
                }
            }
            if let Some(len) = longest {
                limit = i - len;
                break 'scan;
            }
        }
        if limit < d.allowed_length {
            return Vec::new();
        }
        let mut best: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        // The earlier text ending at index `e` (`e < n - 1`): how many tokens it shares with the
        // window's end, read backward, then the token after it.
        for e in 0..n - 1 {
            let mut len = 0;
            while len <= e && w[e - len] == w[n - 1 - len] {
                len += 1;
            }
            let len = len.min(limit);
            if len >= d.allowed_length {
                let next = w[e + 1];
                let slot = best.entry(next).or_insert(0);
                *slot = (*slot).max(len);
            }
        }
        let max_exponent = if d.base > 1.000_001 {
            (88.722_84_f32 / d.base.ln()) as i32
        } else {
            0
        };
        best.into_iter()
            .filter(|&(t, _)| !d.breakers.is_single(t))
            .map(|(t, len)| {
                let mut e = (len - d.allowed_length) as i32;
                if max_exponent > 0 {
                    e = e.min(max_exponent);
                }
                (
                    t,
                    (f64::from(d.multiplier) * f64::from(d.base).powi(e)) as f32,
                )
            })
            .collect()
    }

    /// `[1 2 3 1 2 3 1 2]` read backward is `2 1 3 2 1 3 2 1`. The suffix `2 1` (length 2)
    /// recurs 3 and 6 tokens back; the suffix `2 1 3 2 1` (length 5) recurs 3 back. In both
    /// the token after the earlier text is a 3, so 3 is the one token that would extend a
    /// repeat, by 5: `0.8 * 1.75^(5 - 2)` = 0.8 * 5.359375 = 4.2875.
    #[test]
    fn the_longest_repeat_sets_the_penalty() {
        let d = dry(0.8, 1.75, 2, 64, Breakers::none());
        let got = run(&d, &[1, 2, 3, 1, 2, 3, 1, 2]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].0, 3);
        assert!((got[0].1 - 4.2875).abs() < 1e-5, "{got:?}");
    }

    /// `[1 2 3 4 1 2 3]`: the suffix `1 2 3` (length 3) occurred before, followed by a 4;
    /// `0.8 * 1.75^(3 - 2)` = 1.4 on token 4 and nothing else.
    #[test]
    fn a_repeat_one_past_the_allowed_length_costs_base_times_multiplier() {
        let d = dry(0.8, 1.75, 2, 64, Breakers::none());
        let got = run(&d, &[1, 2, 3, 4, 1, 2, 3]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].0, 4);
        assert!((got[0].1 - 1.4).abs() < 1e-6, "{got:?}");
    }

    /// A repeat of exactly `allowed_length` tokens is penalized at `multiplier * base^0`, one
    /// token less is not.
    #[test]
    fn the_allowed_length_is_where_the_penalty_starts() {
        let d = dry(0.5, 2.0, 2, 64, Breakers::none());
        // `1 2` recurs: length 2 = allowed, penalty 0.5 on the token after the earlier `1 2` (a 9).
        let got = run(&d, &[1, 2, 9, 1, 2]);
        assert_eq!(got, vec![(9, 0.5)]);
        // `2` alone recurs: length 1 < 2.
        assert!(run(&d, &[1, 2, 9, 3, 2]).is_empty());
    }

    /// A history no longer than `allowed_length` holds no repeat DRY looks at. Three tokens
    /// `5 5 5` do: the suffix `5 5` (length 2 = allowed) also ends at the second token, and the
    /// token after that is a 5, so a 5 would extend a repeat: `1 * 2^(2 - 2)` = 1.
    #[test]
    fn a_short_history_is_untouched() {
        let d = dry(1.0, 2.0, 2, 64, Breakers::none());
        assert!(run(&d, &[]).is_empty());
        assert!(run(&d, &[5, 5]).is_empty());
        assert_eq!(run(&d, &[5, 5, 5]), vec![(5, 1.0)]);
    }

    /// Only the latest `penalty_last_n` ids are read: the repeat is out of the window.
    #[test]
    fn the_window_bounds_the_scan() {
        let h = [1, 2, 9, 1, 2];
        assert_eq!(
            run(&dry(0.5, 2.0, 2, 5, Breakers::none()), &h),
            vec![(9, 0.5)]
        );
        assert!(run(&dry(0.5, 2.0, 2, 4, Breakers::none()), &h).is_empty());
    }

    /// A breaker `i` tokens back (the latest id is 0 back) limits a repeat to `i` tokens, and a
    /// one-token breaker is never penalized itself. In `[1 2 3 1 2 3 1 2]` the latest 1 is 1 token
    /// back: with 1 a breaker the limit is 1, below `allowed_length` 2, so nothing is penalized.
    /// With 3 the breaker (it is 2 back, limit 2 = allowed): the repeat of 5 is cut to 2, and the
    /// one token it would penalize is the breaker 3, which is spared.
    #[test]
    fn a_breaker_near_the_end_ends_the_repeat() {
        let mut b = Breakers::none();
        b.add(1, Vec::new());
        let d = dry(0.8, 1.75, 2, 64, b);
        assert!(run(&d, &[1, 2, 3, 1, 2, 3, 1, 2]).is_empty());
        let mut b = Breakers::none();
        b.add(3, Vec::new());
        let d = dry(0.8, 1.75, 2, 64, b);
        assert!(run(&d, &[1, 2, 3, 1, 2, 3, 1, 2]).is_empty());
    }

    /// A breaker of two tokens (`7 8`) matches only when both are there in order: the repeat is
    /// limited to what follows it, and a lone `7` is no breaker.
    #[test]
    fn a_two_token_breaker_needs_both_tokens() {
        let mut b = Breakers::none();
        b.add(7, vec![8]);
        let d = dry(1.0, 2.0, 1, 64, b);
        // Window `5 6 7 8 5 6`: read backward `6 5 8 7 6 5`; the breaker's head 7 is 3 back with
        // its tail 8 after it, so the repeat is limited to 3 - 1 = 2. The suffix `6 5`... recurs
        // before `7 8`? the earlier `5 6` is followed by 7: length 2 (the limit) -> 7 costs 2^(2-1).
        let got = run(&d, &[5, 6, 7, 8, 5, 6]);
        assert_eq!(got, vec![(7, 2.0)], "{got:?}");
        // The same with 7 followed by another token: no breaker, the repeat is as long as it is.
        let got = run(&d, &[5, 6, 7, 9, 5, 6]);
        assert_eq!(got, vec![(7, 2.0)], "{got:?}");
    }

    /// The Z-function version against the definition, over random small alphabets (so repeats
    /// are common), windows, allowed lengths and breakers.
    #[test]
    fn the_scan_equals_the_definition() {
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for case in 0..3000 {
            let alphabet = 2 + next(4) as u32;
            let len = next(40) as usize;
            let history: Vec<u32> = (0..len).map(|_| next(u64::from(alphabet)) as u32).collect();
            let mut b = Breakers::none();
            for _ in 0..next(3) {
                let head = next(u64::from(alphabet)) as u32;
                let tail: Vec<u32> = (0..next(3))
                    .map(|_| next(u64::from(alphabet)) as u32)
                    .collect();
                b.add(head, tail);
            }
            let d = dry(
                0.3 + next(5) as f32 * 0.2,
                1.0 + next(4) as f32 * 0.5,
                next(4) as usize,
                1 + next(45) as usize,
                b,
            );
            assert_eq!(
                run(&d, &history),
                naive(&d, &history),
                "case {case}: {history:?} {d:?}"
            );
        }
    }
}
