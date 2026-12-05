//! What the Ergo body (`crates/gpu-ergo`) runs that the common table ([`coverage::AVAILABLE`]) does
//! not list for it: one row per kernel instance or program step, each citing the function that owns
//! it. A width or a form the kernels have no instance of at the body's step stays an item of
//! [`coverage::check`]; the registry row names this table (`registry::ArchRow::coverage`).

use models::shape::rules;
use models::{Act, Need, PostExpNorm, RopeMode};

use crate::arch::coverage::{Available, Program};

/// The Ergo body's rows (module doc).
pub const AVAILABLE: &[Available] = &[
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu/src/attention_h128.rs Binding over attention_h128_ring.rs (64 or fewer query \
             heads in groups of 8 at head 128, a 512-key window ring or a plane of every \
             position, no sinks, no value scale)",
        runs: |n| {
            matches!(
                n,
                Need::Gqa {
                    head: 128,
                    value: 128,
                    group: 8,
                    window: Some(512) | None,
                    sinks: false,
                    scaled: false,
                }
            )
        },
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu/src/attention_h128_ring.rs norm_pair_kernels (the per-head q/k norm, then the \
             NORM-pair turn over all 128 values) and the NoPE layer's head norm alone",
        runs: |n| {
            matches!(
                n,
                Need::QkRope {
                    qk_norm: true,
                    head: 128,
                    mode: RopeMode::NormTail,
                    dims: 128,
                } | Need::QkRope {
                    qk_norm: true,
                    head: 128,
                    mode: RopeMode::None,
                    dims: 0,
                }
            )
        },
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu/src/route_body.rs sigmoid_256_8 (the biased sigmoid router at 256 experts and \
             the top 8, the kept scores normalized by their sum and scaled at the launch)",
        runs: |n| {
            matches!(n, Need::Router(s) if (s.experts, s.top_k) == (256, 8)
                && s.rule == rules::BIASED_SIGMOID)
        },
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu/src/elem.rs gated_join (the attention's) and gated_join_sum (the feed-forward \
             block's), on the card; model/src/ops.rs GatedJoin on the host",
        runs: |n| matches!(n, Need::Gated { .. }),
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu/src/card_slots.rs card_slot_expert_norm (the card slots, Relu2Leg::enqueue_post) \
             and model/src/ops.rs PostNorm::per_expert (the host leg, HostRun's per-layer norm)",
        runs: |n| {
            matches!(
                n,
                Need::PostExpNorm {
                    form: PostExpNorm::PerExpert { .. }
                }
            )
        },
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu-ergo/src/body.rs shared expert (gpu/src/elem.rs enqueue_rms_norm with \
             ffn_post_shexp_norm after the shared down)",
        runs: |n| matches!(n, Need::SharedNorm { .. }),
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu/src/card_leg.rs Relu2Leg (the routed experts' squared ReLU between the up and \
             down _sel launches) and gpu/src/elem.rs enqueue_relu_sqr (the shared expert's)",
        runs: |n| {
            matches!(
                n,
                Need::ExpertAct {
                    act: Act::ReluSqr,
                    ..
                }
            )
        },
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu-ergo/src/body.rs shared expert (the up and down by name, gpu/src/site.rs ByName)",
        runs: |n| {
            matches!(
                n,
                Need::Shared {
                    ff,
                    sigmoid_gate: false,
                } if ff.is_multiple_of(32)
            )
        },
    },
    Available {
        programs: &[Program::ErgoBody],
        at: "gpu-ergo/src/body.rs dense block (the up and down by name, gpu/src/site.rs ByName, \
             and gpu/src/elem.rs enqueue_relu_sqr between them)",
        runs: |n| matches!(n, Need::ReluSqr { ff } if ff.is_multiple_of(32)),
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::coverage;

    /// Every row is the Ergo body's, and the table is the registry row's: a row of another program
    /// here would cover a need for a body that never reads this table.
    #[test]
    fn the_rows_are_the_ergo_bodys_and_the_registry_names_them() {
        assert!(AVAILABLE.iter().all(|a| a.programs == [Program::ErgoBody]));
        let rows = coverage::rows(models::Arch::Ergo);
        assert_eq!(rows.len(), coverage::AVAILABLE.len() + AVAILABLE.len());
    }
}
