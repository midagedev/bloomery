//! A Muse Glimmer file's placement inputs: the family's half of the path from the file's headers
//! to a plan. The tensors' roles, the typed description and the trunk's stores are read once
//! ([`plan_inputs`]): a windowed layer holds a ring of [`runtime::stores::ring_rows`] rows and a
//! full layer a plane of every position ([`KvLayout::of`]), each row the layer's key and value
//! rows in f16. [`read_plan`] refuses a file whose features no program runs, every one listed.
//! The plan is the Glimmer body's (`crates/gpu-glimmer`, `Program::GlimmerBody`): the common
//! hybrid plan over the description ([`PlanInputs`]), whole on one card. The model has no routed
//! expert, so the plan holds none: a machine that names an expert tier card is refused by name
//! and no stack pages. The prompt pass's buffers are a reserve the body states
//! (`PlanInputs::with_prompt_reserve`).

use gguf::Split;

use super::hparams::Hparams;
use super::spec;
use crate::arch::place_hybrid;
pub use crate::arch::place_hybrid::PlaceError;
use crate::placement::PlacementError;

/// The body's plan inputs: the common hybrid plan over the description, carrying the file's
/// hyperparameters for the body (the rope's base and pairing, the epsilons).
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The plan inputs of `split` as the file is (the description, the roles, the stores and the
/// hyperparameters): what a gate that feeds ids reads, whatever the features only the tokenizer
/// and the tool-call parser carry.
pub fn plan_inputs(split: &Split) -> Result<PlanInputs, PlacementError> {
    let hp = Hparams::read(split)?;
    let read = spec::read(split)?;
    PlanInputs::new("Glimmer", hp, read.tensors, read.spec)
}

/// [`plan_inputs`] with the refusals: `Err` for a file with a feature no program runs, every one
/// listed (a start's read).
pub fn read_plan(split: &Split) -> Result<PlanInputs, PlacementError> {
    plan_inputs(split)?.runnable()
}

#[cfg(test)]
mod tests {
    use gguf::GgmlType;

    use super::super::names;
    use super::*;
    use crate::arch::names::blk;
    use crate::arch::synthetic::{Ty, V, header_typed};
    use crate::placement::workstation::{self, CardSpec};
    use crate::placement::{CardFormat, PlanLevers};

    /// A weight stem and the types a file holds it in.
    type StemTypes = (&'static str, &'static [GgmlType]);

    /// The types of each weight stem of ISTA-DASLab's `Muse-Glimmer-1.5-30B-GSQ-RCO-<name>.gguf`, over
    /// the file's 52 layers.
    const PUBLISHED: [(&str, [StemTypes; 10]); 4] = [
        (
            "IQ2_S",
            [
                ("token_embd", &[GgmlType::BF16]),
                ("output", &[GgmlType::IQ3_S]),
                (
                    "attn_q",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                    ],
                ),
                ("attn_k", &[GgmlType::Q8_0]),
                ("attn_v", &[GgmlType::Q8_0]),
                (
                    "attn_gate",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                    ],
                ),
                (
                    "attn_output",
                    &[
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                        GgmlType::Q4_K,
                    ],
                ),
                (
                    "ffn_gate",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
                (
                    "ffn_up",
                    &[
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
                (
                    "ffn_down",
                    &[
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
            ],
        ),
        (
            "IQ2_XS",
            [
                ("token_embd", &[GgmlType::BF16]),
                ("output", &[GgmlType::Q3_K]),
                (
                    "attn_q",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
                ("attn_k", &[GgmlType::Q8_0]),
                ("attn_v", &[GgmlType::Q8_0]),
                (
                    "attn_gate",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                    ],
                ),
                (
                    "attn_output",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
                (
                    "ffn_gate",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                    ],
                ),
                (
                    "ffn_up",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                    ],
                ),
                (
                    "ffn_down",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
            ],
        ),
        (
            "IQ3_S",
            [
                ("token_embd", &[GgmlType::BF16]),
                ("output", &[GgmlType::IQ4_XS]),
                (
                    "attn_q",
                    &[
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q3_K,
                        GgmlType::Q4_K,
                    ],
                ),
                ("attn_k", &[GgmlType::Q8_0]),
                ("attn_v", &[GgmlType::Q8_0]),
                (
                    "attn_gate",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
                (
                    "attn_output",
                    &[
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q3_K,
                        GgmlType::Q4_K,
                    ],
                ),
                (
                    "ffn_gate",
                    &[
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q3_K,
                        GgmlType::Q4_K,
                    ],
                ),
                (
                    "ffn_up",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q3_K,
                    ],
                ),
                (
                    "ffn_down",
                    &[
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q3_K,
                    ],
                ),
            ],
        ),
        (
            "IQ3_XXS",
            [
                ("token_embd", &[GgmlType::BF16]),
                ("output", &[GgmlType::IQ4_XS]),
                (
                    "attn_q",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                        GgmlType::Q4_K,
                    ],
                ),
                ("attn_k", &[GgmlType::Q8_0]),
                ("attn_v", &[GgmlType::Q8_0]),
                (
                    "attn_gate",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                        GgmlType::Q4_K,
                    ],
                ),
                (
                    "attn_output",
                    &[
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                        GgmlType::Q4_K,
                    ],
                ),
                (
                    "ffn_gate",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ1_M,
                        GgmlType::IQ2_XXS,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q3_K,
                    ],
                ),
                (
                    "ffn_up",
                    &[
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
                (
                    "ffn_down",
                    &[
                        GgmlType::IQ1_S,
                        GgmlType::IQ2_XS,
                        GgmlType::IQ2_S,
                        GgmlType::IQ3_XXS,
                        GgmlType::IQ3_S,
                        GgmlType::IQ4_XS,
                        GgmlType::Q2_K,
                        GgmlType::Q2_0,
                        GgmlType::Q3_K,
                    ],
                ),
            ],
        ),
    ];

    const LAYERS: usize = 52;
    const EMBD: u64 = 6_656;
    const HEAD: u64 = 128;
    const FF: u64 = 19_968;

    /// A header of the published model's shapes (but for its vocabulary, the synthetic header's two ids)
    /// whose layer `l` holds the `l`-th type of each stem's list, round and round.
    fn published(tag: &str, stems: &[StemTypes]) -> Split {
        let of = |stem: &str, l: usize| {
            let (_, types) = stems.iter().find(|(s, _)| *s == stem).expect(stem);
            Ty::Of(types[l % types.len()])
        };
        let (q, kv) = (32 * HEAD, 2 * HEAD);
        let mut tensors = vec![
            (names::token_embd(), vec![EMBD, 2], of("token_embd", 0)),
            (names::output_norm(), vec![EMBD], Ty::F32),
            (names::output(), vec![EMBD, 2], of("output", 0)),
        ];
        for l in 0..LAYERS {
            for (stem, len) in [
                (names::ATTN_NORM, EMBD),
                (names::ATTN_Q_NORM, HEAD),
                (names::ATTN_K_NORM, HEAD),
                (names::POST_ATTN_NORM, EMBD),
                (names::FFN_NORM, EMBD),
                (names::POST_FFW_NORM, EMBD),
            ] {
                tensors.push((blk(l, stem), vec![len], Ty::F32));
            }
            for (stem, dims) in [
                (names::ATTN_Q, [EMBD, q]),
                (names::ATTN_K, [EMBD, kv]),
                (names::ATTN_V, [EMBD, kv]),
                (names::ATTN_GATE, [EMBD, q]),
                (names::ATTN_OUTPUT, [q, EMBD]),
                (names::FFN_GATE, [EMBD, FF]),
                (names::FFN_UP, [EMBD, FF]),
                (names::FFN_DOWN, [FF, EMBD]),
            ] {
                let word = stem.trim_end_matches(".weight");
                tensors.push((blk(l, stem), dims.to_vec(), of(word, l)));
            }
        }
        let keys = [
            ("block_count", V::U32(LAYERS as u32)),
            ("embedding_length", V::U32(EMBD as u32)),
            ("context_length", V::U32(131_072)),
            ("feed_forward_length", V::U32(FF as u32)),
            ("attention.head_count", V::U32(32)),
            ("attention.head_count_kv", V::U32(2)),
            ("attention.key_length", V::U32(HEAD as u32)),
            ("attention.value_length", V::U32(HEAD as u32)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
            ("attention.sliding_window", V::U32(2_048)),
            (
                "attention.sliding_window_pattern",
                V::Bools((0..LAYERS).map(|l| l % 4 != 3).collect()),
            ),
            ("rope.freq_base", V::F32(5e5)),
            ("logit_scale", V::F32(0.196_116_13)),
            ("final_logit_softcapping", V::F32(20.0)),
        ];
        let global = [
            ("tokenizer.ggml.pre", V::Str("gpt-4o")),
            ("tokenizer.chat_template", V::Str("{{ bos }}{{ messages }}")),
        ];
        let path = header_typed(tag, "muse-glimmer", &keys, &global, &tensors);
        let split = Split::open(&path).expect("the synthetic header opens");
        std::fs::remove_file(&path).expect("remove the synthetic header");
        split
    }

    /// Every published GSQ-RCO file has a launch for each of its weights, the BF16 embedding among them,
    /// and plans whole on one 32 GB card. Mutants: a type without its dense entry in the kernel table
    /// (`placement::kernels`); `glimmer::roles` naming no BF16 table the body reads in its words.
    #[test]
    fn the_published_low_bit_files_have_no_refused_feature_and_plan_on_one_card() {
        const MIB: u64 = 1 << 20;
        let card = CardSpec {
            name: "32 GB card",
            total_bytes: 32_607 * MIB,
            driver_reserve_bytes: 32_607 * MIB - 33_766_244_352,
            device: None,
            free_bytes: None,
            held_by: None,
            integrated: false,
            margin_bytes: None,
            compute_capability: None,
            granule_bytes: workstation::GRANULE,
        };
        for (name, stems) in &PUBLISHED {
            let inputs =
                read_plan(&published(name, stems)).unwrap_or_else(|e| panic!("{name}: {e}"));
            for t in &inputs.model.tensors {
                let form = inputs.model.card_format(t);
                assert!(form.is_some(), "{name}: {} ({})", t.name, t.ty);
                if t.name == names::token_embd() {
                    assert_eq!(
                        form,
                        Some(CardFormat::Bf16Raw),
                        "{name}: the lookup reads words"
                    );
                }
            }
            let machine = workstation::plan_on(card, inputs.model.layers);
            let plan = inputs
                .plan(&machine, 32_768, &PlanLevers::default())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(plan.cards.len(), 1, "{name}");
        }
    }
}
