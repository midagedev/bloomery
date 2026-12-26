//! What the Ling 3.3 gate fixture reads as. The fixture is a cut of the checkpoint folder
//! (`tools/fixture-cuts/ling33.json`), not a requantized GGUF: six of its layers, their weights the
//! source's own bits, with the first eight experts of each of the router's eight groups and those
//! experts' rows of the router and its bias. This module states the cut from the reader's side
//! ([`cut_of`]), so a gate holds the file it opens to it.
//!
//! | fixture layer | source layer | what it is |
//! |---|---|---|
//! | f0 | L0 | delta, dense |
//! | f1 | L4 | delta, routed |
//! | f2 | L5 | delta, routed |
//! | f3 | L7 | latent, routed |
//! | f4 | L64 | delta, routed, clamped |
//! | f5 | L71 | latent, routed, clamped |

use super::hparams::{Hparams, Kind};
use crate::fixture::FixtureError;

/// Fixture layer `f` holds source layer `LAYERS[f]` (the table above).
pub const LAYERS: [usize; 6] = [0, 4, 5, 7, 64, 71];

/// The experts the fixture keeps of each of the router's groups, the group's first.
pub const EXPERTS_A_GROUP: usize = 8;

/// What the cut keeps of each layer: the mixer, a dense block, a bound on the activation.
const KINDS: [(Kind, bool, bool); 6] = [
    (Kind::Kda, true, false),
    (Kind::Kda, false, false),
    (Kind::Kda, false, false),
    (Kind::Csa, false, false),
    (Kind::Kda, false, true),
    (Kind::Csa, false, true),
];

/// The hyperparameters the fixture cut from `src` must read as: the source's, with [`LAYERS`]' own
/// mixers and bounds, their dense lead and [`EXPERTS_A_GROUP`] experts a group.
///
/// # Errors
/// A source whose layer is not of the kind the table gives it, by layer: a cut that lost a kind would
/// pass a gate that no longer runs it. A source whose router has no groups, by the count's key.
pub fn cut_of(src: &Hparams) -> Result<Hparams, FixtureError> {
    for (f, (&l, want)) in LAYERS.iter().zip(KINDS).enumerate() {
        let got = (l < src.n_layer).then(|| {
            let bound = src.clamp[l] > 0.0 && src.clamp_shared[l] > 0.0;
            (src.kind(l), src.dense(l), bound)
        });
        if got != Some(want) {
            return Err(FixtureError::Mismatch {
                what: "the layer map".into(),
                detail: format!(
                    "source layer {l} (fixture {f}) is {got:?}, the cut keeps it {want:?}"
                ),
            });
        }
    }
    let groups = src.experts.groups.ok_or_else(|| FixtureError::Metadata {
        key: "expert_group_count".into(),
        detail: "limits no choice; the cut keeps experts by their group".into(),
    })?;
    let of = |v: &[f32]| LAYERS.map(|l| v[l]).to_vec();
    let mut cut = Hparams {
        n_layer: LAYERS.len(),
        kinds: LAYERS.map(|l| src.kinds[l]).to_vec(),
        dense_lead: KINDS.iter().filter(|(_, dense, _)| *dense).count(),
        clamp: of(&src.clamp),
        clamp_shared: of(&src.clamp_shared),
        ..src.clone()
    };
    cut.experts.n_expert = groups.count as usize * EXPERTS_A_GROUP;
    Ok(cut)
}

/// Synthetic headers of the family, for the unit tests of every reader of one.
#[cfg(test)]
pub(crate) mod header {
    use gguf::Split;
    use gguf::arch::bailingmoe3::{ARCH, PRE};
    use models::{KdaGate, RouterGroups};

    use super::super::hparams::{Hparams, Indexer, Kind};
    use crate::arch::delta_mla::Mla;
    use crate::arch::kda;
    use crate::arch::names::{self, blk};
    use crate::arch::noaux::Experts;
    use crate::arch::synthetic::{Ty, V, header_typed};

    /// A key and its value.
    pub(crate) type Kv = Vec<(&'static str, V)>;
    /// A tensor's name, dims and type.
    pub(crate) type Tensors = Vec<(String, Vec<u64>, Ty)>;

    /// The released model's hyperparameters.
    pub(crate) fn released() -> Hparams {
        let clamp: Vec<f32> = (0..72).map(|l| if l < 64 { 0.0 } else { 10.0 }).collect();
        Hparams {
            n_layer: 72,
            n_embd: 4096,
            n_head: 64,
            n_vocab: 157_184,
            n_ctx_train: 1_048_576,
            rms_eps: 1e-6,
            kinds: (0..72)
                .map(|l| if l % 8 == 7 { Kind::Csa } else { Kind::Kda })
                .collect(),
            kda: kda::Keys {
                conv: 4,
                head_dim: 128,
            },
            gate: KdaGate::Sigmoid { lower_bound: -5.0 },
            mla: Mla {
                q_lora: 1536,
                kv_lora: 512,
                head_k: 192,
                head_v: 128,
                pe: 64,
            },
            rope_base: 2e7,
            sections: Some([8, 12, 12, 0]),
            indexer: Indexer {
                heads: 32,
                d: 128,
                top_k: 2048,
                kpool: 4,
                norm_eps: 1e-6,
            },
            dense_lead: 4,
            dense_ff: 10_240,
            experts: Experts {
                n_expert: 512,
                n_used: 8,
                ff: 1280,
                n_shared: 1,
                shared_width: 1280,
                weights_scale: 2.5,
                weights_norm: true,
                groups: Some(RouterGroups { count: 8, used: 4 }),
            },
            clamp: clamp.clone(),
            clamp_shared: clamp,
            defaults: Vec::new(),
        }
    }

    /// The architecture's keys of a file of `hp`, as llama.cpp's converter writes them.
    pub(crate) fn keys(hp: &Hparams) -> Kv {
        let u = |v: usize| V::U32(v as u32);
        let e = &hp.experts;
        let groups = e.groups.expect("the family's router has groups");
        let KdaGate::Sigmoid { lower_bound } = hp.gate else {
            panic!("the family's decay is bounded");
        };
        let kv = |k: &Kind| i32::from(*k == Kind::Csa);
        let sections = hp.sections.expect("the file states them");
        vec![
            ("block_count", u(hp.n_layer)),
            ("context_length", u(hp.n_ctx_train)),
            ("embedding_length", u(hp.n_embd)),
            ("vocab_size", u(hp.n_vocab)),
            ("feed_forward_length", u(hp.dense_ff)),
            ("leading_dense_block_count", u(hp.dense_lead)),
            ("attention.head_count", u(hp.n_head)),
            (
                "attention.head_count_kv",
                V::I32s(hp.kinds.iter().map(kv).collect()),
            ),
            ("attention.key_length", u(hp.mla.row())),
            ("attention.value_length", u(hp.mla.head_v)),
            ("attention.key_length_mla", u(hp.mla.head_k)),
            ("attention.value_length_mla", u(hp.mla.head_v)),
            ("attention.q_lora_rank", u(hp.mla.q_lora)),
            ("attention.kv_lora_rank", u(hp.mla.kv_lora)),
            ("attention.layer_norm_rms_epsilon", V::F32(hp.rms_eps)),
            ("attention.layer_norm_epsilon", V::F32(hp.indexer.norm_eps)),
            ("attention.indexer.head_count", u(hp.indexer.heads)),
            ("attention.indexer.key_length", u(hp.indexer.d)),
            ("attention.indexer.top_k", u(hp.indexer.top_k)),
            ("attention.indexer.kpool", u(hp.indexer.kpool)),
            ("attention.indexer.kpool_select_tail", V::Bool(true)),
            ("rope.dimension_count", u(hp.mla.pe)),
            (
                "rope.dimension_sections",
                V::I32s(sections.map(|n| n as i32).to_vec()),
            ),
            ("rope.freq_base", V::F32(hp.rope_base)),
            ("ssm.conv_kernel", u(hp.kda.conv)),
            ("kda.head_dim", u(hp.kda.head_dim)),
            ("kda.safe_gate", V::Bool(true)),
            ("kda.gate_lower_bound", V::F32(lower_bound)),
            ("expert_count", u(e.n_expert)),
            ("expert_used_count", u(e.n_used)),
            ("expert_group_count", V::U32(groups.count.into())),
            ("expert_group_used_count", V::U32(groups.used.into())),
            ("expert_feed_forward_length", u(e.ff)),
            ("expert_shared_count", u(e.n_shared)),
            ("expert_shared_feed_forward_length", u(e.shared_width)),
            ("expert_gating_func", u(2)),
            ("expert_weights_scale", V::F32(e.weights_scale)),
            ("expert_weights_norm", V::Bool(e.weights_norm)),
            ("swiglu_clamp_exp", V::F32s(hp.clamp.clone())),
            ("swiglu_clamp_shexp", V::F32s(hp.clamp_shared.clone())),
        ]
    }

    /// `keys` with `key` set to `v`, or without it.
    pub(crate) fn with_key(mut keys: Kv, key: &'static str, v: Option<V>) -> Kv {
        keys.retain(|(k, _)| *k != key);
        keys.extend(v.map(|v| (key, v)));
        keys
    }

    /// The type the test files hold a tensor of `stem` in: the indexer and what llama.cpp's converter
    /// leaves F32, the routed stacks the lead's fast mix (IQ2_XXS gate and up, Q3_K down), the per-head
    /// latents Q8_0 and every other matrix Q4_K.
    fn ty(stem: &str, dims: &[u64]) -> Ty {
        match stem {
            _ if dims.len() == 1 || stem.starts_with("indexer") || stem.starts_with("ssm_conv") => {
                Ty::F32
            }
            "ssm_a" | "ssm_beta.weight" | "attn_gate.weight" | "ffn_gate_inp.weight" => Ty::F32,
            "attn_k_b.weight" | "attn_v_b.weight" | "attn_q_b.weight" | "attn_kv_a_mqa.weight" => {
                Ty::Q8_0
            }
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" => Ty::Iq2Xxs,
            "ffn_down_exps.weight" => Ty::Q3K,
            _ => Ty::Q4K,
        }
    }

    /// The tensors of a file of `hp`, in the reader's dims.
    pub(crate) fn tensors(hp: &Hparams) -> Tensors {
        let (e, v) = (hp.n_embd as u64, hp.n_vocab as u64);
        let mut out = vec![
            (names::token_embd(), vec![e, v], Ty::Q4K),
            (names::output(), vec![e, v], Ty::Q8_0),
            (names::output_norm(), vec![e], Ty::F32),
        ];
        for l in 0..hp.n_layer {
            out.extend(hp.layer_dims(l).into_iter().map(|(stem, dims)| {
                let ty = ty(stem, &dims);
                (blk(l, stem), dims, ty)
            }));
        }
        out
    }

    /// The template's markers the parsers are named by.
    const TEMPLATE: &str = "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}\
         </arg_value>\n</tool_call>{{ '<role>ASSISTANT</role>\\n<think>' }}";

    /// The file of `kv` and `tensors`, opened; the file is removed once its header is read.
    pub(crate) fn open(tag: &str, kv: &Kv, tensors: &Tensors) -> Split {
        open_pre(tag, PRE, kv, tensors)
    }

    /// [`open`] of a file whose pre-tokenizer is `pre`.
    pub(crate) fn open_pre(tag: &str, pre: &'static str, kv: &Kv, tensors: &Tensors) -> Split {
        let global = [
            ("tokenizer.ggml.pre", V::Str(pre)),
            ("tokenizer.chat_template", V::Str(TEMPLATE)),
        ];
        let path = header_typed(&format!("ling33-{tag}"), ARCH, kv, &global, tensors);
        let split = Split::open(&path);
        std::fs::remove_file(&path).expect("removes the header");
        split.expect("opens")
    }

    /// The file of `hp`.
    pub(crate) fn file(tag: &str, hp: &Hparams) -> Split {
        open(tag, &keys(hp), &tensors(hp))
    }
}

#[cfg(test)]
mod tests {
    use super::header::{file, released};
    use super::*;

    /// The cut of the released model holds a dense and a routed delta layer, a latent one and a clamped
    /// one of each mixer, eight experts of every group, and a file of it reads back as the statement.
    #[test]
    fn the_cut_reads_back_as_its_statement() {
        let cut = cut_of(&released()).expect("the released model has every kind");
        assert_eq!(
            (cut.n_layer, cut.dense_lead, cut.experts.n_expert),
            (6, 1, 64)
        );
        assert_eq!(cut.clamp, [0.0, 0.0, 0.0, 0.0, 10.0, 10.0]);
        assert_eq!(
            Hparams::read(&file("cut", &cut)).expect("the cut reads"),
            cut
        );
    }

    /// A source whose layer changed kind is refused by the layer.
    #[test]
    fn a_source_that_lost_a_kind_is_refused() {
        let base = released();
        let mut mixer = base.clone();
        mixer.kinds[7] = Kind::Kda;
        let mut bound = base.clone();
        bound.clamp_shared[64] = 0.0;
        let dense = Hparams {
            dense_lead: 5,
            ..base.clone()
        };
        let short = Hparams {
            n_layer: 71,
            ..base
        };
        for (src, layer) in [(mixer, 7), (bound, 64), (dense, 4), (short, 71)] {
            let e = cut_of(&src).expect_err("a kind is gone").to_string();
            assert!(e.contains(&format!("source layer {layer} ")), "{e}");
        }
    }
}
