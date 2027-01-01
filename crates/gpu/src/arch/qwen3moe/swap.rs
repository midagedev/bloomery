//! The qwen3moe chain's routed stack table for the residency machine
//! ([`crate::host::swap`]), one owner for every body of the family: the common
//! table ([`PlanStacks`]) over the family's facts, each layer's stacks checked
//! against the types the body's card leg runs them in. A body names its leg
//! ([`CardLeg`]: what its refusals call it, and its program, whose leg arms
//! are `placement::accepts`'s) and builds its table with [`stacks`]: `swap35`
//! is Qwen3.6's, `swap38` Qwen3.8's.
//!
//! **The check.** A layer the body's plan gives card experts holds a gate and
//! an up of one type its gate·up launches read and a down of a type its down
//! launches read ([`accepts::leg_runs`], the arms the plan's rule reads too, so
//! a plan the rule passes holds no layer this refuses); a layer the plan gives
//! no card expert is not checked: the machine keeps each layer's card count,
//! so none of its stacks ever reaches the leg.

use crate::GpuError;
use crate::host::swap_source::{FileStacks, PlanStacks, StackFacts};
use gguf::quant::GgmlType;
use model::arch::names::routed_stacks;
use model::placement::ModelTensors;
use model::placement::accepts::{self, Program};

/// A body's card leg: what its refusals call it, and the program whose leg
/// arms it runs ([`accepts::leg_arms`]).
pub(super) trait CardLeg {
    /// What the table's refusals name.
    const WHAT: &'static str;

    /// The program the leg is.
    const PROGRAM: Program;
}

/// The file types `pred` holds, in the file format's id order: the lists a
/// refusal names.
fn listed(pred: fn(GgmlType) -> bool) -> Vec<GgmlType> {
    (0..64)
        .map(GgmlType::from_u32)
        .filter(|&ty| !matches!(ty, GgmlType::Unknown(_)) && pred(ty))
        .collect()
}

/// Layer `l`'s card-leg contract under the leg `L` (module doc): a gate and an
/// up of one gate·up type and a down type the down launches read; refused by
/// name otherwise, the arms' types listed.
fn check<L: CardLeg>(l: usize, [gate, up, down]: [GgmlType; 3]) -> Result<(), GpuError> {
    let arms = accepts::leg_arms(L::PROGRAM)
        .ok_or_else(|| GpuError::shape(L::WHAT, format!("{:?} runs no card leg", L::PROGRAM)))?;
    if accepts::leg_runs(L::PROGRAM, [gate, up, down]) != Some(true) {
        return Err(GpuError::shape(
            L::WHAT,
            format!(
                "layer {l}'s gate {gate}, up {up} and down {down}: the card leg runs a \
                 gate and an up of one type, {:?}, and a down of {:?}",
                listed(arms.gate_up),
                listed(arms.down)
            ),
        ));
    }
    Ok(())
}

/// The stacks of `model`'s layers, each layer's types read from its tensors:
/// every layer holds all three stacks, each layer `carded` names (one the
/// plan gives card experts) checked against the leg `L`, the whole card range
/// the map, every layer routed. Refused by name, under `L::WHAT`: a layer
/// without all three stacks, and a carded layer the leg refuses; a layer
/// `carded` refuses fails with its error. Load-time only.
pub(super) fn stacks<L: CardLeg>(
    model: &ModelTensors,
    carded: impl Fn(usize) -> Result<bool, GpuError>,
) -> Result<PlanStacks, GpuError> {
    let table = PlanStacks::of(
        model,
        StackFacts {
            what: L::WHAT,
            names: routed_stacks,
            check: None,
            empty: false,
            map_layers: None,
            unrouted: Vec::new(),
        },
    )?;
    for l in 0..model.layers {
        if let &[gate, up, down] = table.types(l)
            && carded(l)?
        {
            check::<L>(l, [gate, up, down])?;
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::super::swap35::LegSplit;
    use super::super::swap38::Leg38;
    use super::*;
    use model::placement::{ModelTensor, Role};

    /// A model whose layer `l` holds stacks of `types(l)` (gate, up, down),
    /// the eight experts of a stack no bigger than its bytes need.
    fn model(layers: usize, types: impl Fn(usize) -> [GgmlType; 3]) -> ModelTensors {
        let mut tensors = Vec::new();
        for l in 0..layers {
            for (name, ty) in routed_stacks(l).into_iter().zip(types(l)) {
                tensors.push(ModelTensor {
                    name,
                    shard: 0,
                    layer: Some(l),
                    role: Role::RoutedExperts,
                    ty,
                    dims: vec![256, 64, 8],
                    file_bytes: 1,
                    gathered_rows: None,
                });
            }
        }
        ModelTensors {
            tensors,
            layers,
            experts: 8,
            experts_used: 2,
            bf16_words: |_| false,
            dense_slab: None,
        }
    }

    /// What `L` makes of one layer of `types`: `Ok` or the refusal's text.
    fn layer<L: CardLeg>(types: [GgmlType; 3]) -> Result<(), String> {
        match stacks::<L>(&model(1, |_| types), |_| Ok(true)) {
            Ok(_) => Ok(()),
            Err(GpuError::Shape { what, detail }) => {
                assert_eq!(what, L::WHAT, "the refusal names the leg");
                Err(detail)
            }
            Err(e) => panic!("a shape refusal, not {e}"),
        }
    }

    /// Qwen3.6's leg: the dispatch's types (a Q4_K or Q5_K gate and up of one
    /// type with a Q4_K, Q5_K or Q6_K down) and the common leg's (a Q2_K, Q3_K, Q6_K, Q8_0, Q2_0,
    /// IQ2_XS, IQ2_S, IQ1_S, IQ1_M, Q1_0, IQ3_XXS, IQ3_S or IQ4_XS gate and up of one
    /// type with a down any of the common down arm's types) are card layers; a
    /// gate and up of two types, and a carded layer with a stack of a type no
    /// card launch runs (an MXFP4 gate: no prompt GEMM, an MXFP4 down) are
    /// refused by name, the
    /// refusal listing both arms' types in file order. PIN(2026-10-22): the
    /// IQ4_XS and Q6_K gate and up and the Q5_1 down moved from refused to card
    /// layers when `placement::accepts` gave the body the common leg's arms;
    /// the IQ3_S gate and up and down joined both arms with its prompt GEMM.
    /// PIN(2026-10-25): the IQ2_XS, IQ2_S, IQ1_S and IQ1_M gate and up and down
    /// joined both arms with their prompt GEMMs; an MXFP4 gate and up stand for
    /// the type with none.
    /// PIN(2026-12-24): a Q3_K down joined it, which the common leg launches
    /// (`q3k_down_sel`) and whose prompt GEMM the table named before.
    /// PIN(2026-12-31): a Q1_0 gate and up and down joined both arms with `gemm_q1_0`, a Q2_K one with
    /// `gemm_q2k`, and a Q3_K and a Q2_0 gate and up, whose downs ran, the gate·up arm
    /// (`q3k_gate_up_sel`, `q2_0_gate_up_sel`): the all-Q3_K layer moved from refused.
    /// Mutant: the dispatch's arms (`accepts::qwen35_gate_up`/`qwen35_down`)
    /// for the common ones in `leg_arms` — the IQ4_XS, Q6_K, Q8_0 and IQ3_XXS
    /// layers are refused.
    #[test]
    fn qwen36s_leg_checks_a_card_layer_against_its_launches() {
        use GgmlType::{
            IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, Q1_0,
            Q2_0, Q2_K, Q3_K, Q4_K, Q5_1, Q5_K, Q6_K, Q8_0,
        };
        for ok in [
            [Q4_K, Q4_K, Q4_K],
            [Q4_K, Q4_K, Q3_K],
            [Q4_K, Q4_K, Q6_K],
            [Q5_K, Q5_K, Q5_K],
            [Q5_K, Q5_K, Q6_K],
            [Q4_K, Q4_K, Q5_1],
            [IQ4_XS, IQ4_XS, Q4_K],
            [Q8_0, Q8_0, Q8_0],
            [IQ3_XXS, IQ3_XXS, IQ4_NL],
            [IQ3_S, IQ3_S, IQ4_XS],
            [Q6_K, Q6_K, Q4_K],
            [Q6_K, Q6_K, Q8_0],
            [IQ2_XXS, IQ2_XXS, IQ2_XXS],
            [IQ2_XS, IQ2_XS, IQ2_XS],
            [IQ2_S, IQ2_S, IQ2_S],
            [IQ1_S, IQ1_S, IQ1_S],
            [IQ1_M, IQ1_M, IQ1_M],
            [Q1_0, Q1_0, IQ1_S],
            [Q1_0, Q1_0, Q1_0],
            [Q2_K, Q2_K, Q2_K],
            [Q3_K, Q3_K, Q3_K],
            [Q2_0, Q2_0, Q2_0],
        ] {
            assert_eq!(layer::<LegSplit>(ok), Ok(()), "{ok:?}");
        }
        for bad in [
            [MXFP4, MXFP4, Q4_K],
            [Q4_K, Q4_K, MXFP4],
            [Q4_K, Q5_K, Q4_K],
            [Q4_K, Q6_K, Q4_K],
            [Q6_K, Q8_0, Q6_K],
        ] {
            let text = layer::<LegSplit>(bad).expect_err(&format!("{bad:?} is refused"));
            // PIN(2026-11-14): Q2_0 joined the down list (`q2_0_gemv_sel32` in `card_down_runs`).
            // PIN(2026-10-23): IQ2_XXS joined both lists. The common card leg gained its gated
            // gate·up (`iq2_xxs_gate_up_sel`) and its down; `card_gate_up_runs`/`card_down_runs`
            // name it, and the IQ2_XXS card layer above passes. Mutant: IQ2_XXS dropped from
            // `card_gate_up_runs` (the list and that layer both turn red).
            assert!(
                text.contains("layer 0's gate")
                    && text.ends_with(
                        "a gate and an up of one type, [Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, \
                         IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q1_0, Q2_0], and a down of [Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, \
                         IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q1_0, Q2_0]"
                    ),
                "{text}"
            );
        }
    }

    /// Qwen3.8's leg (`accepts::qwen38_gate_up` and `accepts::qwen38_down`: the
    /// planes leg's types that have a prompt GEMM): a Q2_K, Q3_K, Q4_K, Q5_K, IQ2_XXS,
    /// IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q1_0, Q2_0 or NVFP4 gate and up
    /// of one type with a down of the down arm's types (the 32-value Q5_1,
    /// Q8_0, IQ4_NL, NVFP4 and Q2_0 and the 128-value K-quants and i-quants,
    /// Q3_K, Q4_K, Q5_K and Q6_K among them) is a card layer, and the refusal's text
    /// lists those types; a gate and up of two types, a gate type no part
    /// reads (Q5_1) and a down type with no prompt GEMM (MXFP4) are
    /// refused. A checkpoint folder's NVFP4 rows layer is a card layer whose
    /// leg runs NVFP4's planes (`card38::leg_types`), every other its listed
    /// types. Mutants: `qwen38_down` as it was before 2026-12-04 (the
    /// 32-value down form only) — the Q4_K, Q5_K and Q6_K down layers are
    /// refused; the listed types passed to the leg as they are — the rows
    /// layer runs NVFP4_ROWS.
    #[test]
    fn qwen38s_leg_keeps_its_table() {
        use GgmlType::{
            IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, NVFP4, NVFP4_ROWS, Q1_0, Q2_0, Q2_K, Q3_K, Q4_K,
            Q5_1, Q5_K, Q6_K, Q8_0,
        };
        // PIN(2026-12-05): the Q4_K, Q5_K and Q6_K downs moved from refused to card layers when
        // 942b71302 (2026-12-04) widened `accepts::qwen38_down` to the 128-value down form
        // (`DownAct::Q8Act`) for Qwen4 UD-Q4_K_XL's Q5_K and Q6_K downs, with its own PIN beside
        // `qwen38_arms_are_its_legs_launches`; this test was not moved with it. Derived: the
        // down arm's types are that test's set in file order. Mutant: `qwen38_down` back to
        // `Some((e, DownAct::Q8Blocks32))` (the three layers below are refused and the list
        // below loses its 128-value types).
        for (ok, card) in [
            ([Q4_K, Q4_K, Q5_1], (Q4_K, Q5_1)),
            ([Q5_K, Q5_K, Q8_0], (Q5_K, Q8_0)),
            ([IQ3_XXS, IQ3_XXS, IQ4_NL], (IQ3_XXS, IQ4_NL)),
            ([IQ3_S, IQ3_S, Q5_1], (IQ3_S, Q5_1)),
            ([IQ4_XS, IQ4_XS, Q8_0], (IQ4_XS, Q8_0)),
            ([Q1_0, Q1_0, IQ4_NL], (Q1_0, IQ4_NL)),
            ([Q2_K, Q2_K, Q2_K], (Q2_K, Q2_K)),
            ([Q3_K, Q3_K, Q2_0], (Q3_K, Q2_0)),
            ([Q2_0, Q2_0, Q2_0], (Q2_0, Q2_0)),
            ([NVFP4, NVFP4, NVFP4], (NVFP4, NVFP4)),
            ([NVFP4_ROWS, NVFP4_ROWS, NVFP4_ROWS], (NVFP4, NVFP4)),
            ([Q4_K, Q4_K, Q4_K], (Q4_K, Q4_K)),
            ([Q4_K, Q4_K, Q5_K], (Q4_K, Q5_K)),
            ([Q4_K, Q4_K, Q6_K], (Q4_K, Q6_K)),
            // PIN(2026-12-24): Q3_K moved here from the refused downs: the common leg's
            // `q3k_down_sel` is its decode arm beside the prompt GEMM it had.
            ([Q4_K, Q4_K, Q3_K], (Q4_K, Q3_K)),
        ] {
            assert_eq!(layer::<Leg38>(ok), Ok(()), "{ok:?}");
            let table = stacks::<Leg38>(&model(1, |_| ok), |_| Ok(true)).unwrap();
            assert_eq!(
                super::super::card38::leg_types(&table, 0).unwrap(),
                card,
                "{ok:?}"
            );
        }
        for bad in [[Q4_K, Q4_K, MXFP4], [Q4_K, Q5_K, Q5_1], [Q5_1, Q5_1, Q5_1]] {
            let text = layer::<Leg38>(bad).expect_err(&format!("{bad:?} is refused"));
            // PIN(2026-12-31): Q2_K, Q3_K and Q2_0 joined the gate·up list and Q2_K the down's
            // (`q2_k_gate_up_sel`, `q3k_gate_up_sel`, `q2_0_gate_up_sel`, `q2_k_gemv_sel`).
            // PIN(2026-11-14): Q2_0 joined the down list (`gemm_q2_0` its prompt GEMM, the common
            // leg's `q2_0_gemv_sel32` its decode arm).
            // PIN(2026-10-23): IQ2_XXS joined the gate·up list: `gemm_iq2xxs` is its prompt GEMM and
            // the common leg's `iq2_xxs_gate_up_sel` its decode arm. Mutant: IQ2_XXS dropped from
            // `card_gate_up_runs` (this text turns red).
            // PIN(2026-10-22): IQ3_S joined the list. `qwen38_gate_up` reads the planes leg's
            // gate·up types that have a prompt GEMM, and `gemm_iq3s` gave IQ3_S one; the gate·up
            // dispatch runs it on the leg's shared arm. Mutant: IQ3_S dropped from
            // `card_gate_up_runs` (the list and the IQ3_S card layer above both turn red).
            assert_eq!(
                text,
                format!(
                    "layer 0's gate {}, up {} and down {}: the card leg runs a gate and an up \
                     of one type, [Q2_K, Q3_K, Q4_K, Q5_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, \
                     IQ1_M, NVFP4, Q1_0, Q2_0], and a down of [Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, \
                     IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, NVFP4, Q1_0, Q2_0]",
                    bad[0], bad[1], bad[2]
                )
            );
        }
    }

    /// The refusal names the layer that breaks the contract, whatever layers
    /// come before it, and a layer missing a stack is refused by the common
    /// table's own name. Mutant: the check run on the first layer only — the
    /// layer 2 arm catches it.
    #[test]
    fn the_table_checks_every_layer() {
        use GgmlType::{MXFP4, Q4_K, Q6_K};
        let three = |l: usize| {
            if l == 2 {
                [MXFP4, MXFP4, Q4_K]
            } else {
                [Q4_K, Q4_K, Q6_K]
            }
        };
        match stacks::<LegSplit>(&model(4, three), |_| Ok(true)) {
            Err(GpuError::Shape { detail, .. }) => {
                assert!(detail.starts_with("layer 2's gate mxfp4"), "{detail}");
            }
            _ => panic!("layer 2 is refused by name"),
        }
        let mut short = model(2, |_| [Q4_K, Q4_K, Q6_K]);
        short.tensors.pop();
        assert!(
            matches!(
                stacks::<LegSplit>(&short, |_| Ok(true)),
                Err(GpuError::Tensor { .. })
            ),
            "a layer without its down is a missing tensor"
        );
    }

    /// A layer the plan gives no card expert loads whatever its types: the
    /// leg never runs its stacks, so a gate and an up of two card types (or an
    /// MXFP4 gate and up on Qwen3.6's leg) is refused only on a carded layer.
    /// Mutant: the check run on every layer whatever `carded` says — the
    /// uncarded arms are refused.
    #[test]
    fn a_layer_with_no_card_expert_is_not_checked() {
        use GgmlType::{MXFP4, Q4_K, Q5_K};
        for bad in [[Q4_K, Q5_K, Q4_K], [MXFP4, MXFP4, Q4_K]] {
            let two = model(2, |_| bad);
            assert!(
                stacks::<LegSplit>(&two, |_| Ok(false)).is_ok(),
                "{bad:?} on layers with no card expert loads"
            );
            match stacks::<LegSplit>(&two, |l| Ok(l == 1)) {
                Err(GpuError::Shape { detail, .. }) => {
                    assert!(detail.starts_with("layer 1's gate"), "{detail}");
                }
                _ => panic!("{bad:?} on carded layer 1 is refused by name"),
            }
        }
    }
}
