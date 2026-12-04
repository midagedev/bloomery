//! The routed feed-forward layer of the noaux_tc families (DeepSeek-V3's router): sigmoid scores,
//! a selection bias that steers the choice only, the kept scores renormalized and scaled, and an
//! ungated shared expert of `expert_feed_forward_length · expert_shared_count` values. Which
//! layers are routed and the experts' activation stay with the family.

use gguf::Split;
use models::{Act, Ffn, Moe, Router, Score, Shared};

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
        one_expert_group(split, router)?;
        Ok(Experts {
            n_expert,
            n_used,
            ff,
            n_shared,
            shared_width,
            weights_scale: finite_positive(split, "expert_weights_scale")?,
            weights_norm: meta_bool(split, "expert_weights_norm")?,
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
