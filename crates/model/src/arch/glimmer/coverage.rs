//! What the Muse Glimmer body (`crates/gpu-glimmer`) runs that the common table
//! ([`coverage::AVAILABLE`]) does not list for it: one row per kernel instance or program step,
//! each citing the function that owns it. A width or a form the kernels have no instance of at
//! the body's step stays an item of [`coverage::check`]; the registry row names this table
//! (`registry::ArchRow::coverage`).

use models::{Need, RopeMode};

use crate::arch::coverage::{Available, Program};

/// The sliding layers' window, in keys: the one the ring's row count and the windowed launches
/// are cut for ([`models::shape::GqaInst`]'s head-128 window row at a group of sixteen reads the
/// window as a launch word, so the table holds the family's one value).
const WINDOW: u32 = 2048;

/// The Glimmer body's rows (module doc).
pub const AVAILABLE: &[Available] = &[
    Available {
        programs: &[Program::GlimmerBody],
        at: "gpu/src/attention_h128.rs Binding over attention_h128_ring.rs (32 query heads over \
             2 key heads at head 128: the two packs of eight, flash_gqa_h128_swa \
             gqa_flash_seg_h128_swa_p2, a 2,048-key window ring or a plane of every position, \
             no sinks, no value scale)",
        runs: |n| {
            matches!(
                n,
                Need::Gqa {
                    head: 128,
                    value: 128,
                    group: 16,
                    window: Some(WINDOW) | None,
                    sinks: false,
                    scaled: false,
                }
            )
        },
    },
    Available {
        programs: &[Program::GlimmerBody],
        at: "gpu/src/attention_h128_ring.rs norm_pair_kernels (the per-head q/k norm, then the \
             rope's turn over all 128 values, NORM pairs in Meta's file and rotate-half pairs in \
             the folder) and the NoPE layers' head norm alone",
        runs: |n| {
            matches!(
                n,
                Need::QkRope {
                    qk_norm: true,
                    head: 128,
                    mode: RopeMode::NormTail | RopeMode::Neox,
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
        programs: &[Program::GlimmerBody],
        at: "gpu/src/attention_h128.rs OutGate::Proj (the gate projection of the layer input, \
             q_norm'd attention times its sigmoid through q38 gqa_out_gate_f32)",
        runs: |n| matches!(n, Need::OutGateProj),
    },
    Available {
        programs: &[Program::GlimmerBody],
        at: "gpu/src/elem.rs gated_join via GatedJoin::of_sandwich (each sublayer's output \
             weight-normed at the post-norm epsilon, added scaled by the residual's weights)",
        runs: |n| {
            matches!(
                n,
                Need::Sandwich {
                    add: [1.0, 1.0],
                    ..
                }
            )
        },
    },
    Available {
        programs: &[Program::GlimmerBody],
        at: "gpu-glimmer/src/body.rs dense block (the gate and up by name, gpu/src/site.rs \
             ByName, elem.rs enqueue_swiglu between them and the down by name; the pass's \
             site::gated rows)",
        runs: |n| matches!(n, Need::DenseFfn { ff } if ff.is_multiple_of(256)),
    },
    Available {
        programs: &[Program::GlimmerBody],
        at: "gpu/src/head.rs enqueue_softcapped (elem.rs scale_rows + softcap_rows over the \
             head's logits)",
        runs: |n| matches!(n, Need::LogitEpilogue { .. }),
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::coverage;

    /// Every row is the Glimmer body's, and the table is the registry row's: a row of another
    /// program here would cover a need for a body that never reads this table.
    #[test]
    fn the_rows_are_the_glimmer_bodys_and_the_registry_names_them() {
        assert!(
            AVAILABLE
                .iter()
                .all(|a| a.programs == [Program::GlimmerBody])
        );
        let rows = coverage::rows(models::Arch::MuseGlimmer);
        assert_eq!(rows.len(), coverage::AVAILABLE.len() + AVAILABLE.len());
    }

    /// The real file's attention (32 query heads over 2 key heads: a group of sixteen, the window
    /// 2,048 or none) is a row's, and no other group or window is. Mutants: the group of the row
    /// at 8; the window at 512.
    #[test]
    fn the_real_files_attention_is_a_row_and_no_other_width_is() {
        let gqa = |group, window| Need::Gqa {
            head: 128,
            value: 128,
            group,
            window,
            sinks: false,
            scaled: false,
        };
        let runs = |n: &Need| AVAILABLE.iter().any(|a| (a.runs)(n));
        assert!(runs(&gqa(16, Some(2048))), "the sliding layers");
        assert!(runs(&gqa(16, None)), "the full layers");
        assert!(!runs(&gqa(2, Some(2048))) && !runs(&gqa(8, None)));
        assert!(!runs(&gqa(16, Some(512))), "another window");
    }
}
