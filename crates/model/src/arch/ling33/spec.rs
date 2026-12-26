//! The Ling 3.3 reader's [`ModelSpec`]. A delta layer is a [`Mixer::DeltaRule`] of
//! [`DeltaKind::KdaFullRank`]: the decay and the output gate one full-rank projection each. A latent
//! layer is a [`Mixer::Latent`] that caches a latent and the roped key values a position, absorbs its
//! up-projections, gates each head's output by one value of the layer input and selects: a
//! [`Selector::TokenPool`] of [`PoolRule::GatedLayerNorm`] pools. The first layers are dense, every
//! other routes a sigmoid over the best groups of experts beside one shared expert, and a layer's
//! bound, where the file gives one, holds its experts' activation from above after the activation.
//!
//! The draft of the same release (DSpark, a file of its own) reads this trunk's hidden rows after
//! layers 55, 63 and 71, plain residual rows that need no fact here; its registry row names it.

use gguf::Split;
use models::{
    Act, Arch, ChatSpec, DeltaKind, DeltaRule, Ffn, KdaGate, Latent, LatentUp, LayerSpec, Mixer,
    ModelSpec, Need, OutGate, PoolRule, Residual, Rope, Selector, Shared,
};

use super::hparams::{Hparams, Kind};
use super::roles;
use crate::arch::coverage::{self, Available, Program};
use crate::arch::rules::{ArchRules, ChatParsers, ClampOrder};
use crate::arch::{Read, chat_from_template, chat_of, rules_of, spec_u32};
use crate::placement::PlacementError;

/// What the Ling 3.3 body runs that the common table ([`coverage::AVAILABLE`]) does not list for it, a
/// row a part, citing the owner of its shape. The router's instances are the table's own
/// (`models::shape`): the released file's 512 experts and the cut's 64, the same rule.
pub const AVAILABLE: &[Available] = &[
    Available {
        programs: &[Program::Ling33Body],
        at: "gpu/src/linear/kda_sites.rs (a full-rank forget and gate) over gpu/src/linear/mixer_kda.rs",
        runs: |n| {
            matches!(
                n,
                Need::DeltaRule {
                    kind: DeltaKind::KdaFullRank {
                        gate: KdaGate::Sigmoid { .. }
                    },
                    d: 128,
                    conv: 4,
                    k_heads,
                    v_heads,
                } if k_heads == v_heads
            )
        },
    },
    Available {
        programs: &[Program::Ling33Body],
        at: "gpu/src/arch/latent_roped.rs over gpu/src/flash.rs (cached rows of 64 roped values and a \
             latent of 512), and gpu/src/linear/out_gate.rs attn_out_gate_sigmoid_head",
        runs: |n| match n {
            Need::Latent {
                latent: 512,
                rope: 64,
                up: LatentUp::Absorbed { qk: 128, v: 128 },
            }
            | Need::LatentOutGateHead => true,
            Need::LatentPe { width } => *width == 64,
            _ => false,
        },
    },
    Available {
        programs: &[Program::Ling33Body],
        at: "gpu/src/latent.rs index_pool_ln_rope, gpu/src/kpool.rs kpool_score_roped and \
             gpu/src/qsa.rs qsa_topk",
        runs: |n| {
            matches!(
                n,
                Need::GatedLayerNormPool {
                    heads: 32,
                    d: 128,
                    pool: 4,
                    rope: 64
                }
            )
        },
    },
    Available {
        programs: &[Program::Ling33Body],
        at: "gpu/src/route_body.rs sigmoid_grouped_512_8 and sigmoid_grouped_64_8, and \
             gpu-deepseek41/src/shared_routed.rs (the dense and the ungated shared SwiGLU blocks)",
        runs: |n| match n {
            Need::Router(s) => models::shape::select_router(*s)
                .is_ok_and(|r| r.body == models::shape::RouterBody::GroupedSigmoid),
            Need::DenseFfn { .. } => true,
            _ => coverage::ungated_shared(n),
        },
    },
    Available {
        programs: &[Program::Ling33Body],
        at: "gpu-ling33/src/body.rs (a delta layer's store beside a latent layer's rooms)",
        runs: |n| matches!(n, Need::RecurrentState | Need::MixedTrunk),
    },
];

/// `split`'s description and roles, and the facts the read took from elsewhere than a key.
pub fn read(split: &Split) -> Result<Read, PlacementError> {
    read_as(split, Hparams::read(split)?)
}

/// [`read`] of the file under the keys `hp`, which a gate changed one of.
pub fn read_as(split: &Split, mut hp: Hparams) -> Result<Read, PlacementError> {
    let tensors = roles::classify(split, &hp)?;
    let rules = rules_of(split)?;
    let spec = spec_of(&hp, rules, chat(split, rules)?)?;
    let mut defaults = std::mem::take(&mut hp.defaults);
    defaults.extend([
        rules.rope_pairs_line(),
        rules.clamp_line(),
        rules.router_norm_line(),
    ]);
    defaults.extend(rules.chat_line());
    defaults.extend(rules.facts_lines());
    Ok(Read {
        spec,
        tensors,
        defaults,
        trust: crate::arch::TrustTier::Verified,
    })
}

/// `split`'s chat surface: the file's pre-tokenizer and template with the architecture's parsers. A
/// pre-tokenizer other than the family's, or none, is refused by name.
fn chat(split: &Split, rules: &ArchRules) -> Result<ChatSpec, PlacementError> {
    use gguf::arch::bailingmoe3::PRE;
    let chat = match rules.chat {
        ChatParsers::Fixed { tools, reasoning } => chat_of(split, tools, reasoning)?,
        ChatParsers::FromTemplate => chat_from_template(split)?,
    };
    if chat.pre != PRE {
        return Err(PlacementError::Metadata {
            key: crate::arch::PRE.to_string(),
            detail: format!("is {:?}, not {PRE:?}", chat.pre),
        });
    }
    Ok(chat)
}

/// The activation under the file's bound `limit`, in the order the architecture's row says; 0 bounds
/// nothing.
fn act_of(rules: &ArchRules, limit: f32) -> Result<Act, PlacementError> {
    match rules.clamp {
        _ if limit == 0.0 => Ok(Act::SwiGlu { limit: None }),
        ClampOrder::ActFirst => Ok(Act::SwiGlu { limit: Some(limit) }),
        ClampOrder::GateFirst => Ok(Act::SwiGluGateFirst { limit }),
        ClampOrder::None => Err(PlacementError::Metadata {
            key: "swiglu_clamp_exp".to_owned(),
            detail: format!("is {limit}, and the architecture's row clamps nothing"),
        }),
    }
}

/// Layer `l`'s mixer.
fn mixer_of(hp: &Hparams, rules: &ArchRules, l: usize) -> Result<Mixer, PlacementError> {
    let heads = spec_u32("attention.head_count", hp.n_head)?;
    if hp.kind(l) == Kind::Kda {
        return Ok(Mixer::DeltaRule(DeltaRule {
            kind: DeltaKind::KdaFullRank { gate: hp.gate },
            k_heads: heads,
            v_heads: heads,
            d: spec_u32("kda.head_dim", hp.kda.head_dim)?,
            conv: spec_u32("ssm.conv_kernel", hp.kda.conv)?,
        }));
    }
    let rope = Rope {
        mode: rules.pairs,
        dims: spec_u32("rope.dimension_count", hp.mla.pe)?,
        base: hp.rope_base,
        yarn: None,
        factors: false,
    };
    Ok(Mixer::Latent(Latent {
        up: LatentUp::Absorbed {
            qk: spec_u32("attention.key_length_mla", hp.mla.nope())?,
            v: spec_u32("attention.value_length_mla", hp.mla.head_v)?,
        },
        rope: Some(rope),
        out_gate: OutGate::ProjHead,
        select: Some(Selector::TokenPool {
            heads: spec_u32("attention.indexer.head_count", hp.indexer.heads)?,
            d: spec_u32("attention.indexer.key_length", hp.indexer.d)?,
            top_k: spec_u32("attention.indexer.top_k", hp.indexer.top_k)?,
            pool: spec_u32("attention.indexer.kpool", hp.indexer.kpool)?,
            rule: PoolRule::GatedLayerNorm {
                key_eps: hp.indexer.norm_eps,
                rope,
            },
        }),
        ..hp.mla.latent(hp.n_head)?
    }))
}

/// Layer `l`'s description.
fn layer_of(hp: &Hparams, rules: &ArchRules, l: usize) -> Result<LayerSpec, PlacementError> {
    let ffn = if hp.dense(l) {
        Ffn::Dense {
            ff: spec_u32("feed_forward_length", hp.dense_ff)?,
            act: Act::SwiGlu { limit: None },
        }
    } else {
        let mut moe = hp.experts.moe(act_of(rules, hp.clamp[l])?)?;
        let act = act_of(rules, hp.clamp_shared[l])?;
        moe.shared = moe.shared.map(|s| Shared { act, ..s });
        Ffn::Moe(moe)
    };
    Ok(LayerSpec {
        mixer: mixer_of(hp, rules, l)?,
        ffn,
        residual: Residual::Plain,
        extras: Vec::new(),
    })
}

/// The description of the file `hp` was read from, with the architecture's row `rules` and the chat
/// surface `chat`.
pub fn spec_of(
    hp: &Hparams,
    rules: &ArchRules,
    chat: ChatSpec,
) -> Result<ModelSpec, PlacementError> {
    Ok(ModelSpec {
        arch: Arch::Ling33,
        hidden: spec_u32("embedding_length", hp.n_embd)?,
        vocab: spec_u32("vocab_size", hp.n_vocab)?,
        ctx_train: spec_u32("context_length", hp.n_ctx_train)?,
        rms_eps: hp.rms_eps,
        layers: (0..hp.n_layer)
            .map(|l| layer_of(hp, rules, l))
            .collect::<Result<Vec<_>, _>>()?,
        mtp: Vec::new(),
        hc: None,
        engram: None,
        encoder: None,
        logit_epilogue: None,
        chat,
        loop_: None,
    })
}

#[cfg(test)]
mod tests {
    use models::{KdaGate, ReasoningFormat, RopeMode, RouterGroups, RouterNorm, Score, ToolFormat};

    use super::super::fixture::header::{file, keys, open_pre, released, tensors};
    use super::*;

    fn described() -> Read {
        read(&file("spec", &released())).expect("the released file is described")
    }

    /// Both mixers as the checkpoint runs them: the full-rank delta rule, and the latent layer with one
    /// gate value a head over the pools of four its indexer keeps.
    #[test]
    fn the_two_mixers_are_described() {
        let spec = described().spec;
        assert_eq!((spec.layers.len(), spec.mtp.len()), (72, 0));
        let Mixer::DeltaRule(d) = &spec.layers[6].mixer else {
            panic!("layer 6 is a delta layer");
        };
        assert_eq!(
            d.kind,
            DeltaKind::KdaFullRank {
                gate: KdaGate::Sigmoid { lower_bound: -5.0 }
            }
        );
        assert_eq!((d.k_heads, d.v_heads, d.d, d.conv), (64, 64, 128, 4));
        let Mixer::Latent(a) = &spec.layers[7].mixer else {
            panic!("layer 7 is a latent layer");
        };
        assert_eq!((a.heads, a.q_lora, a.latent, a.pe), (64, 1536, 512, 64));
        assert_eq!(a.up, LatentUp::Absorbed { qk: 128, v: 128 });
        assert_eq!(a.out_gate, OutGate::ProjHead);
        let rope = Rope {
            mode: RopeMode::NormTail,
            dims: 64,
            base: 2e7,
            yarn: None,
            factors: false,
        };
        assert_eq!(a.rope, Some(rope));
        assert_eq!(
            a.select,
            Some(Selector::TokenPool {
                heads: 32,
                d: 128,
                top_k: 2048,
                pool: 4,
                rule: PoolRule::GatedLayerNorm {
                    key_eps: 1e-6,
                    rope
                },
            })
        );
    }

    /// The dense lead, the grouped router, and the last eight layers' bound on both kinds of expert.
    #[test]
    fn the_feed_forward_blocks_are_described() {
        let spec = described().spec;
        let plain = Act::SwiGlu { limit: None };
        for l in 0..4 {
            assert_eq!(
                spec.layers[l].ffn,
                Ffn::Dense {
                    ff: 10_240,
                    act: plain
                }
            );
        }
        for l in 4..72 {
            let Ffn::Moe(m) = &spec.layers[l].ffn else {
                panic!("layer {l} routes");
            };
            assert_eq!(
                (m.experts, m.top_k, m.expert_ff, m.latent),
                (512, 8, 1280, None)
            );
            assert_eq!(
                (m.router.score, m.router.norm),
                (Score::Sigmoid, RouterNorm::SelectedSum)
            );
            assert_eq!(m.router.groups, Some(RouterGroups { count: 8, used: 4 }));
            assert_eq!((m.router.bias, m.router.scale), (true, 2.5));
            let act = if l < 64 {
                plain
            } else {
                Act::SwiGlu { limit: Some(10.0) }
            };
            let shared = m.shared.as_ref().expect("a shared expert");
            assert_eq!(
                (m.act, shared.act, shared.ff),
                (act, act, 1280),
                "layer {l}"
            );
        }
    }

    /// Each expert's bound is its own key's.
    #[test]
    fn the_two_bounds_are_read_apart() {
        let mut hp = released();
        hp.clamp_shared[70] = 0.0;
        hp.clamp[71] = 4.0;
        let spec = read(&file("bounds", &hp)).expect("described").spec;
        let acts = |l: usize| match &spec.layers[l].ffn {
            Ffn::Moe(m) => (m.act, m.shared.as_ref().expect("shared").act),
            Ffn::Dense { .. } => panic!("layer {l} routes"),
        };
        let at = |limit| Act::SwiGlu { limit };
        assert_eq!(acts(70), (at(Some(10.0)), at(None)));
        assert_eq!(acts(71), (at(Some(4.0)), at(Some(10.0))));
    }

    /// The chat surface, and what the read took from the architecture's row.
    #[test]
    fn the_chat_surface_and_the_facts_are_named() {
        let r = described();
        assert_eq!(r.spec.chat.pre, "bailingmoe2");
        assert_eq!(r.spec.chat.tools, Some(ToolFormat::GlmXml));
        assert_eq!(r.spec.chat.reasoning, Some(ReasoningFormat::THINK));
        for said in [
            "rope pairs = ",
            "swiglu clamp = act-first",
            "ssm_a = +exp(A_log)",
        ] {
            assert!(r.defaults.iter().any(|d| d.starts_with(said)), "{said}");
        }
    }

    /// A vocabulary cut by another pre-tokenizer gives other ids: refused, not served.
    #[test]
    fn another_pre_tokenizer_is_refused_by_name() {
        let hp = released();
        let split = open_pre("pre", "qwen2", &keys(&hp), &tensors(&hp));
        let e = read(&split).expect_err("refused").to_string();
        assert!(
            e.contains("tokenizer.ggml.pre") && e.contains("bailingmoe2"),
            "{e}"
        );
    }
}
