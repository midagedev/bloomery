//! The routed feed-forward layer of the noaux_tc families (DeepSeek-V3's router): sigmoid scores,
//! a selection bias that steers the choice only, the kept scores renormalized and scaled, and an
//! ungated shared expert of `expert_feed_forward_length · expert_shared_count` values. Which
//! layers are routed and the experts' activation stay with the family.
//!
//! A family whose router first keeps the best groups of experts (DeepSeek-V3's
//! `group_limited_topk`) reads its keys with [`Experts::read_grouped`]; [`Experts::pick`] is the
//! choice on the host, the reference the card's router is held to.

use std::cmp::Ordering;

use gguf::Split;
use models::{Act, Ffn, Moe, Router, RouterGroups, Score, Shared};

use crate::arch::stems::{MOE_ROUTER, MOE_STACKS, SELECTION_BIAS, SHARED, Stem, join, req};
use crate::arch::{
    expert_counts, finite_positive, meta_bool, metadata, mul, one_expert_group, optional_usize,
    positive, sigmoid_gating, spec_u32,
};
use crate::placement::{PlacementError, Role};

/// The router's selection bias, which this family's file always carries.
const BIAS: &[Stem] = &[req(SELECTION_BIAS, Role::Router)];

/// A routed layer's feed-forward block: the router with its selection bias, the routed stacks and
/// the shared expert.
pub(in crate::arch) const BLOCK: &[Stem] = &join::<9>(&[MOE_ROUTER, BIAS, MOE_STACKS, SHARED]);

/// Every key [`Experts::read`] reads, by suffix.
pub(in crate::arch) const KEYS: &[&str] = &[
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "expert_shared_feed_forward_length",
    "expert_gating_func",
    "expert_weights_scale",
    "expert_weights_norm",
    "expert_group_count",
    "expert_group_used_count",
];

/// A routed layer's sigmoid router and experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Experts {
    /// `expert_count`.
    pub n_expert: usize,
    /// `expert_used_count`.
    pub n_used: usize,
    /// `expert_feed_forward_length`: one routed expert's width.
    pub ff: usize,
    /// `expert_shared_count`: shared experts, run as one block.
    pub n_shared: usize,
    /// The shared block's width: `expert_shared_feed_forward_length` when the file carries it,
    /// else `ff · n_shared`.
    pub shared_width: usize,
    /// `expert_weights_scale`: the factor on the kept weights.
    pub weights_scale: f32,
    /// `expert_weights_norm`: the kept weights are renormalized to sum to one.
    pub weights_norm: bool,
    /// `expert_group_count` and `expert_group_used_count` when they limit the choice.
    pub groups: Option<RouterGroups>,
}

/// What the router keeps for one token, the best first.
#[derive(Clone, Debug, PartialEq)]
pub struct Picks {
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Why [`Experts::pick`] has no choice to give.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PickError {
    #[error("the router's {what}: {got} values for {want} experts")]
    Len {
        what: &'static str,
        got: usize,
        want: usize,
    },
    #[error("the {what} {at} is not finite")]
    NotFinite { what: &'static str, at: usize },
}

/// The places of the `k` greatest of `v`, the greatest first, an equal value to the lower place.
/// The values are finite or `-inf`.
fn best(v: &[f32], k: usize) -> Vec<usize> {
    let mut at: Vec<usize> = (0..v.len()).collect();
    at.sort_by(|&a, &b| {
        v[b].partial_cmp(&v[a])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    at.truncate(k);
    at
}

impl Experts {
    /// The shared block's width.
    #[must_use]
    pub fn shared_ff(&self) -> usize {
        self.shared_width
    }

    /// The router and experts of `split`'s keys; a count of 0, a router other than the sigmoid one
    /// and more than one expert group are errors naming the key, `router` the family's router in
    /// the group refusal.
    pub(in crate::arch) fn read(
        split: &Split,
        router: &str,
        defaults: &mut Vec<String>,
    ) -> Result<Experts, PlacementError> {
        let e = Experts::read_ungrouped(split, defaults)?;
        one_expert_group(split, router)?;
        Ok(e)
    }

    /// [`Experts::read`] for a family whose router runs the group stage: `expert_group_count` equal
    /// groups of experts, of which a token's choice keeps the `expert_group_used_count` best. Both
    /// keys are required. One group, or every group kept, limits nothing. A count that does not
    /// divide the experts, groups of one expert (a group scores its two best), and kept groups that
    /// are none, more than there are or too few for `expert_used_count` are errors naming the key.
    pub fn read_grouped(
        split: &Split,
        defaults: &mut Vec<String>,
    ) -> Result<Experts, PlacementError> {
        const COUNT: &str = "expert_group_count";
        const USED: &str = "expert_group_used_count";
        let e = Experts::read_ungrouped(split, defaults)?;
        let (count, used) = (positive(split, COUNT)?, positive(split, USED)?);
        let bad = |key, detail| Err(metadata(split, key, detail));
        if used > count {
            return bad(USED, format!("is {used} of {COUNT} {count}"));
        }
        if used == count {
            return Ok(e);
        }
        if !e.n_expert.is_multiple_of(count) || e.n_expert / count < 2 {
            let n = e.n_expert;
            return bad(
                COUNT,
                format!("is {count}; expert_count {n} is not that many groups of two or more"),
            );
        }
        let kept = used * (e.n_expert / count);
        if kept < e.n_used {
            let n = e.n_used;
            return bad(
                USED,
                format!("is {used}: {kept} experts, fewer than expert_used_count {n}"),
            );
        }
        let groups = |key, n: usize| {
            u16::try_from(n)
                .map_err(|_| metadata(split, key, format!("is {n}, more groups than a u16 holds")))
        };
        Ok(Experts {
            groups: Some(RouterGroups {
                count: groups(COUNT, count)?,
                used: groups(USED, used)?,
            }),
            ..e
        })
    }

    /// The router and experts of `split`'s keys but the groups'.
    fn read_ungrouped(
        split: &Split,
        defaults: &mut Vec<String>,
    ) -> Result<Experts, PlacementError> {
        let (n_expert, n_used) = expert_counts(split)?;
        let ff = positive(split, "expert_feed_forward_length")?;
        let n_shared = positive(split, "expert_shared_count")?;
        let shared_width = match optional_usize(split, "expert_shared_feed_forward_length")? {
            Some(0) => {
                return Err(metadata(split, "expert_shared_feed_forward_length", "is 0"));
            }
            Some(w) => w,
            None => mul(split, "expert_shared_count", ff, n_shared)?,
        };
        sigmoid_gating(split, None, defaults)?;
        Ok(Experts {
            n_expert,
            n_used,
            ff,
            n_shared,
            shared_width,
            weights_scale: finite_positive(split, "expert_weights_scale")?,
            weights_norm: meta_bool(split, "expert_weights_norm")?,
            groups: None,
        })
    }

    /// The choice for one token from its `scores` (the sigmoid of each expert's logit) and the
    /// selection `bias`. The key of an expert is its score plus its bias. With [`Experts::groups`]
    /// a group scores the f32 sum of its two greatest keys and only the best groups' experts stay.
    /// The `n_used` greatest keys are kept, best first; equal keys go to the lower expert and equal
    /// groups to the lower group. A weight is the expert's score without the bias, over the kept
    /// scores' sum plus `1e-20` when the file renormalizes (summed in f64 in slot order), times the
    /// file's scale.
    ///
    /// # Errors
    ///
    /// [`PickError`] when a slice is not one value an expert, or a key or a group's score is not
    /// finite.
    pub fn pick(&self, scores: &[f32], bias: &[f32]) -> Result<Picks, PickError> {
        self.pick_steered(scores, bias, bias)
    }

    /// [`Experts::pick`] whose experts are kept by score plus `pick`: with [`Experts::groups`] the
    /// groups are still the ones `bias` chooses, and `pick` orders the experts inside them; with none
    /// `bias` steers nothing. `pick` is `bias` with an amount on the experts a run would rather take
    /// (`runtime::routedial`'s bonus).
    ///
    /// # Errors
    ///
    /// [`Experts::pick`]'s, for either bias.
    pub fn pick_steered(
        &self,
        scores: &[f32],
        bias: &[f32],
        pick: &[f32],
    ) -> Result<Picks, PickError> {
        for (what, v) in [
            ("scores", scores),
            ("selection bias", bias),
            ("steered selection bias", pick),
        ] {
            if v.len() != self.n_expert {
                return Err(PickError::Len {
                    what,
                    got: v.len(),
                    want: self.n_expert,
                });
            }
        }
        let finite = |what, v: &[f32]| match v.iter().position(|x| !x.is_finite()) {
            Some(at) => Err(PickError::NotFinite { what, at }),
            None => Ok(()),
        };
        let mut keys: Vec<f32> = scores.iter().zip(pick).map(|(s, b)| s + b).collect();
        finite("selection key of expert", &keys)?;
        if let Some(g) = self.groups {
            let own: Vec<f32> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
            finite("selection key of expert", &own)?;
            let width = self.n_expert / g.count as usize;
            let sums: Vec<f32> = own
                .chunks(width)
                .map(|group| best(group, 2).iter().map(|&e| group[e]).sum())
                .collect();
            finite("score of expert group", &sums)?;
            let kept = best(&sums, g.used as usize);
            for (g, group) in keys.chunks_mut(width).enumerate() {
                if !kept.contains(&g) {
                    group.fill(f32::NEG_INFINITY);
                }
            }
        }
        let ids = best(&keys, self.n_used);
        let sum = ids.iter().fold(0.0f64, |s, &e| s + f64::from(scores[e])) as f32;
        let divisor = if self.weights_norm { sum + 1e-20 } else { 1.0 };
        Ok(Picks {
            weights: ids
                .iter()
                .map(|&e| scores[e] / divisor * self.weights_scale)
                .collect(),
            ids: ids.iter().map(|&e| e as u32).collect(),
        })
    }

    /// The block's tensors by stem and the dims llama.cpp creates them with on an `e`-value row,
    /// ggml order, `ffn_norm` aside.
    #[must_use]
    pub(in crate::arch) fn dims(&self, e: u64) -> [(&'static str, Vec<u64>); 8] {
        let (n, ff, shared) = (
            self.n_expert as u64,
            self.ff as u64,
            self.shared_ff() as u64,
        );
        [
            ("ffn_gate_inp.weight", vec![e, n]),
            ("exp_probs_b.bias", vec![n]),
            ("ffn_gate_exps.weight", vec![e, ff, n]),
            ("ffn_up_exps.weight", vec![e, ff, n]),
            ("ffn_down_exps.weight", vec![ff, e, n]),
            ("ffn_gate_shexp.weight", vec![e, shared]),
            ("ffn_up_shexp.weight", vec![e, shared]),
            ("ffn_down_shexp.weight", vec![shared, e]),
        ]
    }

    /// The layer's feed-forward description: routed experts and the shared one both of `act`.
    pub(in crate::arch) fn ffn(&self, act: Act) -> Result<Ffn, PlacementError> {
        Ok(Ffn::Moe(self.moe(act)?))
    }

    /// The routed block of [`Experts::ffn`], for a family whose experts run in a latent or norm
    /// their sum: it sets those fields on the block this returns.
    pub(in crate::arch) fn moe(&self, act: Act) -> Result<Moe, PlacementError> {
        Ok(Moe {
            experts: spec_u32("expert_count", self.n_expert)?,
            top_k: spec_u32("expert_used_count", self.n_used)?,
            expert_ff: spec_u32("expert_feed_forward_length", self.ff)?,
            latent: None,
            pre_exp_norm: false,
            post_exp_norm: None,
            sum_norm: false,
            act,
            router: Router {
                score: Score::Sigmoid,
                bias: true,
                norm: models::RouterNorm::from_legacy_bool(self.weights_norm),
                scale: self.weights_scale,
                hash: false,
                groups: self.groups,
            },
            shared: Some(Shared {
                ff: spec_u32("expert_shared_count", self.shared_ff())?,
                act,
                sigmoid_gate: false,
                out_norm: None,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Experts, PickError, Picks};
    use crate::arch::synthetic::{V, header_shaped};
    use models::RouterGroups;

    /// `n` f32 on `[lo, lo + span)`, each exact in f32, from a 32-bit LCG.
    fn seeded(s: &mut u32, n: usize, lo: f32, span: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                lo + ((*s >> 8) as f32 / (1u32 << 24) as f32) * span
            })
            .collect()
    }

    /// Ling 3.3's router at `n_expert` experts.
    fn ling(n_expert: usize) -> Experts {
        Experts {
            n_expert,
            n_used: 8,
            ff: 1280,
            n_shared: 1,
            shared_width: 1280,
            weights_scale: 2.5,
            weights_norm: true,
            groups: Some(RouterGroups { count: 8, used: 4 }),
        }
    }

    /// The publisher's own `group_limited_topk` (`modeling_bailing_moe_v3_3.py`, run by torch 2.16
    /// on the CPU and on a card, the two alike) on the scores and biases of [`seeded`] at the seed:
    /// the experts, the scores over their sum times 2.5, and whether ranking every expert keeps
    /// another set.
    #[test]
    fn the_pick_is_the_publishers() {
        /// Experts, seed, ids, weights, and whether the groups change the set.
        type Case = (usize, u32, [u32; 8], [f32; 8], bool);
        #[rustfmt::skip]
        let cases: [Case; 6] = [
            (512, 1, [357, 422, 426, 401, 415, 37, 358, 73],
             [0.317_634_7, 0.315_128_9, 0.313_108_9, 0.300_468_6, 0.312_36, 0.316_967_8, 0.316_636_3, 0.307_694_9], false),
            (512, 2, [355, 143, 310, 173, 511, 283, 377, 313],
             [0.319_124_3, 0.317_446_2, 0.315_210_9, 0.311_530_3, 0.306_888_8, 0.313_663_1, 0.312_379_1, 0.303_757_4], true),
            (512, 3, [471, 443, 133, 162, 490, 459, 88, 180],
             [0.309_658_5, 0.314_977_8, 0.310_828_6, 0.307_511_1, 0.312_769_4, 0.309_521_9, 0.316_007_9, 0.318_724_8], true),
            (64, 1, [52, 33, 15, 40, 49, 37, 41, 54],
             [0.315_107, 0.325_767_4, 0.324_973_7, 0.317_315, 0.288_855, 0.329_444_3, 0.323_034_2, 0.275_503_4], true),
            (64, 2, [18, 61, 20, 43, 41, 37, 39, 47],
             [0.338_884_5, 0.333_836_2, 0.313_271_6, 0.320_806_2, 0.298_624_5, 0.281_949_5, 0.296_312_2, 0.316_315_2], true),
            (64, 3, [58, 28, 15, 53, 29, 13, 11, 63],
             [0.342_299_7, 0.315_860_4, 0.326_732_8, 0.284_177_5, 0.352_674_6, 0.265_014_8, 0.283_420_3, 0.329_819_9], true),
        ];
        for (n, seed, ids, weights, bites) in cases {
            let mut s = seed;
            let scores = seeded(&mut s, n, 0.0, 1.0);
            let bias = seeded(&mut s, n, -0.125, 0.25);
            let e = ling(n);
            let got = e.pick(&scores, &bias).unwrap();
            assert_eq!(got.ids, ids, "{n} experts, seed {seed}");
            for (g, w) in got.weights.iter().zip(weights) {
                assert!((g - w).abs() < 2e-7, "{n} experts, seed {seed}: {g} {w}");
            }
            let all = Experts { groups: None, ..e }.pick(&scores, &bias).unwrap();
            assert_eq!(all.ids != ids, bites, "{n} experts, seed {seed}");
        }
    }

    /// Equal keys go to the lower expert and equal groups to the lower group: the set torch's CUDA
    /// `topk` keeps at a tie (its CPU `topk` states no order). Mutant: the higher id.
    #[test]
    fn ties_go_to_the_lower_id() {
        let e = ling(64);
        let flat = e.pick(&[0.5; 64], &[0.0; 64]).unwrap();
        assert_eq!(flat.ids, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(flat.weights, [2.5 / 8.0; 8]);
        // Group 7 is the best; 1, 3, 4 and 6 tie for the three places left, and each holds two
        // experts of the tied sum.
        let mut scores = [0.125f32; 64];
        for (g, v) in [(1, 0.5), (3, 0.5), (4, 0.5), (6, 0.5), (7, 0.75)] {
            scores[8 * g + 2] = v;
            scores[8 * g + 5] = v;
        }
        let Picks { ids, .. } = e.pick(&scores, &[0.0; 64]).unwrap();
        assert_eq!(ids, [58, 61, 10, 13, 26, 29, 34, 37]);
    }

    /// The bias steers the choice of the groups as of the experts, and no weight carries it.
    #[test]
    fn the_bias_steers_the_groups_and_no_weight() {
        let e = ling(64);
        let mut bias = [0.0f32; 64];
        bias[56..].fill(0.25);
        let got = e.pick(&[0.5; 64], &bias).unwrap();
        assert_eq!(got.ids, [56, 57, 58, 59, 60, 61, 62, 63]);
        assert_eq!(got.weights, [2.5 / 8.0; 8]);
    }

    /// A steered pick keeps the groups the file's bias keeps and moves the experts within them. Four
    /// groups hold a pair of .9, .8, .7 and .6; .65 goes on experts 42 and 43 (group 5, at .55) and on 26
    /// (group 3, at .1). Group 5 stays out; 26 is taken at .75, ahead of the .7 pair, in the place of 25,
    /// and its weight is that of its score. Mutant: the groups chosen with the steer, which keep group 5
    /// for group 3.
    #[test]
    fn a_steered_pick_keeps_the_groups_and_the_weights() {
        let e = ling(64);
        let mut scores = [0.1f32; 64];
        for (g, v) in [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6), (5, 0.55)] {
            let at = 8 * g + if g == 5 { 2 } else { 0 };
            scores[at..at + 2].fill(v);
        }
        let bias = [0.0f32; 64];
        let mut steer = bias;
        for at in [26, 42, 43] {
            steer[at] = 0.65;
        }
        let plain = e.pick(&scores, &bias).unwrap();
        assert_eq!(plain.ids, [0, 1, 8, 9, 16, 17, 24, 25]);
        let got = e.pick_steered(&scores, &bias, &steer).unwrap();
        assert_eq!(got.ids, [0, 1, 8, 9, 26, 16, 17, 24]);
        let sum = 5.5f32;
        for (&id, w) in got.ids.iter().zip(&got.weights) {
            let want = scores[id as usize] / sum * 2.5;
            assert!((w - want).abs() < 1e-6, "expert {id}: {w} {want}");
        }
        let before = e.pick(&scores, &steer).unwrap();
        assert_eq!(before.ids, [42, 43, 0, 1, 8, 9, 16, 17]);
        // Without groups the one choice is the steered one.
        let free = Experts { groups: None, ..e };
        assert_eq!(
            free.pick_steered(&scores, &bias, &steer).unwrap(),
            free.pick(&scores, &steer).unwrap()
        );
    }

    #[test]
    fn a_pick_refuses_what_has_no_order() {
        let e = ling(64);
        let short = e.pick(&[0.5; 63], &[0.0; 64]).unwrap_err();
        assert_eq!(
            short.to_string(),
            "the router's scores: 63 values for 64 experts"
        );
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bias = [0.0f32; 64];
            bias[17] = v;
            let err = e.pick(&[0.5; 64], &bias).unwrap_err();
            let what = "selection key of expert";
            assert_eq!(err, PickError::NotFinite { what, at: 17 });
        }
        // Two finite keys whose sum passes f32.
        let mut bias = [0.0f32; 64];
        bias[8..10].fill(f32::MAX);
        let err = e.pick(&[0.5; 64], &bias).unwrap_err();
        let what = "score of expert group";
        assert_eq!(err, PickError::NotFinite { what, at: 1 });
    }

    /// The header's router keys, the groups' at `count` and `used`.
    fn header(tag: &str, n_expert: u32, groups: &[(&'static str, u32)]) -> gguf::Split {
        let mut kv = vec![
            ("expert_count", V::U32(n_expert)),
            ("expert_used_count", V::U32(8)),
            ("expert_feed_forward_length", V::U32(1280)),
            ("expert_shared_count", V::U32(1)),
            ("expert_gating_func", V::U32(2)),
            ("expert_weights_scale", V::F32(2.5)),
            ("expert_weights_norm", V::Bool(true)),
        ];
        kv.extend(groups.iter().map(|&(k, v)| (k, V::U32(v))));
        let path = header_shaped(tag, "bailingmoe3", &kv, &[], &[]);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let _ = std::fs::remove_file(&path);
        split
    }

    const COUNT: &str = "expert_group_count";
    const USED: &str = "expert_group_used_count";

    #[test]
    fn a_grouped_family_reads_its_groups_and_the_others_refuse_them() {
        let split = header("noaux_groups", 512, &[(COUNT, 8), (USED, 4)]);
        let e = Experts::read_grouped(&split, &mut Vec::new()).unwrap();
        assert_eq!(e, ling(512));
        let act = models::Act::SwiGlu { limit: None };
        assert_eq!(e.moe(act).unwrap().router.groups, e.groups);
        let err = Experts::read(&split, "this router", &mut Vec::new()).unwrap_err();
        assert!(
            err.to_string()
                .contains("is 8; this router takes one group"),
            "{err}"
        );
        for groups in [[(COUNT, 1), (USED, 1)], [(COUNT, 8), (USED, 8)]] {
            let split = header("noaux_whole", 512, &groups);
            let e = Experts::read_grouped(&split, &mut Vec::new()).unwrap();
            assert_eq!(e.groups, None, "{groups:?}");
        }
    }

    #[test]
    fn a_group_count_the_router_cannot_keep_is_refused_by_its_key() {
        for (n, groups, want) in [
            (512, vec![(COUNT, 8)], USED),
            (512, vec![(USED, 4)], COUNT),
            (512, vec![(COUNT, 8), (USED, 0)], USED),
            (
                512,
                vec![(COUNT, 8), (USED, 9)],
                "is 9 of expert_group_count 8",
            ),
            (512, vec![(COUNT, 7), (USED, 4)], "is not that many groups"),
            (8, vec![(COUNT, 8), (USED, 4)], "groups of two or more"),
            (
                16,
                vec![(COUNT, 8), (USED, 3)],
                "fewer than expert_used_count 8",
            ),
        ] {
            let split = header("noaux_refused", n, &groups);
            let err = Experts::read_grouped(&split, &mut Vec::new()).unwrap_err();
            assert!(err.to_string().contains(want), "want {want:?} in: {err}");
        }
    }
}
