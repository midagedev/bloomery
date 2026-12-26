//! The `ergo` reader's [`ModelSpec`]: every layer grouped-query attention with a per-head q/k
//! norm — windowed on the pattern's windowed layers, where it turns in NORM pairs, and attending
//! every position with no rotation on the pattern's full layers — over a dense squared-ReLU block
//! on the trunk's leading layers and, on the rest, a sigmoid-routed mixture of squared-ReLU
//! experts with no gate whose output each expert's own gain norms and scales
//! ([`PostExpNorm::PerExpert`]), beside a shared squared-ReLU expert with an output norm; each
//! sublayer's output joins the stream through the gated residual ([`Residual::Gated`]). The head
//! is the output projection's values, unscaled and uncapped. The chat surface is the file's own:
//! a SentencePiece tokenizer and the parsers its template teaches. The facts no GGUF key states
//! come from the architecture's description row (`crate::arch::rules`), each recorded in
//! `defaults` with its source.

use gguf::Split;
use models::{
    Act, ChatSpec, Ffn, Gqa, LayerSpec, Mixer, ModelSpec, Moe, OutGate, PostExpNorm, Residual,
    Rope, Router, RouterNorm, Score, Shared,
};

use super::hparams::Hparams;
use super::roles::{self, Kind};
use crate::arch::rules::ChatParsers;
use crate::arch::{Read, chat_from_template, chat_of, spec_u32, spm_pre_default};
use crate::placement::PlacementError;

/// `split`'s description and every tensor's role, and the defaults the key read took with the
/// description row's facts (each with its source).
pub fn read(split: &Split) -> Result<Read, PlacementError> {
    let hp = Hparams::read(split)?;
    let tensors = roles::classify(split, &hp)?;
    let rules = hp.rules;
    let chat = match rules.chat {
        ChatParsers::Fixed { tools, reasoning } => chat_of(split, tools, reasoning)?,
        ChatParsers::FromTemplate => chat_from_template(split)?,
    };
    let spec = spec_of(&hp, chat)?;
    let mut defaults = hp.defaults;
    if let Some(line) = spm_pre_default(split) {
        defaults.push(line);
    }
    defaults.push(rules.rope_pairs_line());
    defaults.push(rules.rope_fallback_line());
    if hp.norm {
        defaults.push(rules.router_norm_line());
    }
    // The spelling the file's tensors carry (the row states the two and the fused rows' order).
    defaults.push(format!("projections = {}", hp.qkv.what()));
    defaults.extend(rules.facts_lines());
    Ok(Read {
        spec,
        tensors,
        defaults,
        trust: crate::arch::TrustTier::Verified,
    })
}

/// The description of the file `hp` was read from, with the chat surface `chat`.
pub(super) fn spec_of(hp: &Hparams, chat: ChatSpec) -> Result<ModelSpec, PlacementError> {
    let layer = |l: usize| -> Result<LayerSpec, PlacementError> {
        let windowed = hp.windowed[l];
        let mixer = Mixer::Gqa(Gqa {
            heads: spec_u32("attention.head_count", hp.heads)?,
            kv_heads: spec_u32("attention.head_count_kv", hp.kv_heads)?,
            head_dim: spec_u32("attention.key_length", hp.head)?,
            value_dim: spec_u32("attention.value_length", hp.head)?,
            // A full layer is NoPE (src/models/ergo.cpp:24-25); a windowed one turns its pairs.
            rope: if windowed {
                Rope {
                    mode: hp.rules.pairs,
                    dims: spec_u32("rope.dimension_count", hp.rope_dims)?,
                    base: hp.rope_base,
                    yarn: None,
                    factors: false,
                }
            } else {
                Rope {
                    mode: models::RopeMode::None,
                    dims: 0,
                    base: 0.0,
                    yarn: None,
                    factors: false,
                }
            },
            qk_norm: true,
            o_norm: false,
            out_gate: OutGate::None,
            select: None,
            window: windowed.then_some(spec_u32("attention.sliding_window", hp.window)?),
            sinks: false,
            value_scale: None,
        });
        let ffn = match hp.kind(l) {
            // src/models/ergo.cpp:145-146: LLM_FFN_RELU_SQR, the up and down alone.
            Kind::Dense => Ffn::Dense {
                ff: spec_u32("feed_forward_length", hp.ff)?,
                act: Act::ReluSqr,
            },
            Kind::Routed => Ffn::Moe(Moe {
                experts: spec_u32("expert_count", hp.experts)?,
                top_k: spec_u32("expert_used_count", hp.used)?,
                expert_ff: spec_u32("expert_feed_forward_length", hp.expert_ff[l])?,
                latent: None,
                pre_exp_norm: false,
                // src/models/ergo.cpp:161 passes the norm epsilon to the mixture;
                // src/llama-graph.cpp:2772-2784 is the per-expert order.
                post_exp_norm: Some(PostExpNorm::PerExpert { eps: hp.eps }),
                sum_norm: false,
                act: Act::ReluSqr,
                router: Router {
                    score: Score::Sigmoid,
                    // src/models/ergo.cpp:64 creates the selection bias required on every routed
                    // layer; src/llama-graph.cpp:2475-2477 adds it for the choice alone.
                    bias: true,
                    norm: if hp.norm {
                        hp.rules.router_norm
                    } else {
                        RouterNorm::None
                    },
                    scale: hp.scale,
                    hash: false,
                    groups: None,
                },
                shared: Some(Shared {
                    ff: spec_u32("expert_shared_feed_forward_length", hp.shared_ff)?,
                    act: Act::ReluSqr,
                    sigmoid_gate: false,
                    // src/models/ergo.cpp:170: the shared expert's output through its own norm.
                    out_norm: Some(hp.eps),
                }),
            }),
        };
        Ok(LayerSpec {
            mixer,
            ffn,
            // src/models/ergo.cpp:129-133, 177-180: the post norm, then the join with the
            // stream scaled by the residual scale.
            residual: Residual::Gated { eps: hp.eps },
            extras: Vec::new(),
        })
    };
    Ok(ModelSpec {
        arch: hp.arch,
        hidden: spec_u32("embedding_length", hp.hidden)?,
        vocab: spec_u32("vocab", hp.vocab)?,
        ctx_train: spec_u32("context_length", hp.context)?,
        rms_eps: hp.eps,
        layers: (0..hp.layers).map(layer).collect::<Result<Vec<_>, _>>()?,
        mtp: Vec::new(),
        hc: None,
        engram: None,
        encoder: None,
        // src/models/ergo.cpp:188-197: the final norm, then the output projection, no epilogue.
        logit_epilogue: None,
        chat,
        loop_: None,
    })
}

#[cfg(test)]
mod tests {
    use models::{Mixer, PostExpNorm, Residual, RouterNorm, Score};

    use super::super::hparams::tests::{keys, keys_at, tensors, typed};
    use super::super::names::Qkv;
    use crate::arch::coverage;
    use crate::arch::synthetic::{V, header_typed};
    use crate::placement::{PlacementError, Role};

    /// [`super::read`] of a header of the small file's `kv` with the chat keys `pre` and a
    /// template, and `tensors`; its value, or its error. The file is removed.
    fn read_with(
        tag: &str,
        pre: &'static str,
        kv: &[(&'static str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> Result<super::Read, PlacementError> {
        let global = [
            ("tokenizer.ggml.model", V::Str("llama")),
            ("tokenizer.ggml.pre", V::Str(pre)),
            ("tokenizer.chat_template", V::Str("{{ messages }}")),
        ];
        let path = header_typed(tag, "ergo", kv, &global, &typed(tensors));
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let read = super::read(&split);
        drop(split);
        let _ = std::fs::remove_file(&path);
        read
    }

    /// The description is the file's: every layer a GQA mixer of 4 heads over 2 of 8 with the q/k
    /// norm — windowed at 16 and turning in NORM pairs of 8 at base 1e6 on the first three layers,
    /// windowless and turning nothing on the last — layer 0 a dense squared-ReLU block of 64, the
    /// rest 8 squared-ReLU experts of 32 at the top 2 behind the biased sigmoid router normalized
    /// and scaled 2.8284271 with a per-expert output norm, beside a shared squared-ReLU expert of
    /// 16 with an output norm; every layer joined by the gated residual at the file's epsilon; the
    /// head unscaled; the pre-tokenizer the SentencePiece one whatever the file says. Mutants: a
    /// field of the file read into another; the rope on a full layer; the per-expert norm in the
    /// aggregate's order; the shared expert's norm dropped; the residual as the alpha/beta mix.
    #[test]
    fn the_description_is_the_files() {
        let read = read_with("ergo-spec", "default", &keys(), &tensors(Qkv::Split))
            .expect("the small file reads");
        let spec = &read.spec;
        assert_eq!(spec.arch, models::Arch::Ergo);
        assert_eq!((spec.hidden, spec.vocab, spec.ctx_train), (32, 2, 4096));
        assert_eq!(spec.rms_eps, 1e-12);
        assert_eq!(spec.layers.len(), 4);
        assert!(spec.logit_epilogue.is_none());
        let mixer = |l: usize| match &spec.layers[l].mixer {
            Mixer::Gqa(g) => g,
            other => panic!("layer {l}: {other:?}"),
        };
        for l in 0..4 {
            let g = mixer(l);
            assert_eq!((g.heads, g.kv_heads, g.head_dim, g.value_dim), (4, 2, 8, 8));
            assert!(g.qk_norm && !g.o_norm && !g.sinks);
            assert_eq!(g.out_gate, models::OutGate::None);
            let windowed = l < 3;
            assert_eq!(g.window, windowed.then_some(16), "layer {l}");
            assert_eq!(
                g.rope,
                if windowed {
                    models::Rope {
                        mode: models::RopeMode::NormTail,
                        dims: 8,
                        base: 1e6,
                        yarn: None,
                        factors: false,
                    }
                } else {
                    models::Rope {
                        mode: models::RopeMode::None,
                        dims: 0,
                        base: 0.0,
                        yarn: None,
                        factors: false,
                    }
                },
                "layer {l}"
            );
            assert_eq!(spec.layers[l].residual, Residual::Gated { eps: 1e-12 });
        }
        assert_eq!(
            spec.layers[0].ffn,
            models::Ffn::Dense {
                ff: 64,
                act: models::Act::ReluSqr
            }
        );
        for l in 1..4 {
            let models::Ffn::Moe(moe) = &spec.layers[l].ffn else {
                panic!("layer {l} routes")
            };
            assert_eq!((moe.experts, moe.top_k, moe.expert_ff), (8, 2, 32));
            assert_eq!(moe.act, models::Act::ReluSqr);
            assert!(!moe.pre_exp_norm && !moe.sum_norm && moe.latent.is_none());
            assert_eq!(
                moe.post_exp_norm,
                Some(PostExpNorm::PerExpert { eps: 1e-12 })
            );
            assert_eq!(
                moe.router,
                models::Router {
                    score: Score::Sigmoid,
                    bias: true,
                    norm: RouterNorm::SelectedSum,
                    scale: 2.828_427,
                    hash: false,
                    groups: None,
                }
            );
            assert_eq!(
                moe.shared,
                Some(models::Shared {
                    ff: 16,
                    act: models::Act::ReluSqr,
                    sigmoid_gate: false,
                    out_norm: Some(1e-12),
                })
            );
        }
        assert_eq!(
            spec.chat.pre, "llama",
            "a SentencePiece file's pre-tokenizer"
        );
        // The roles: the fused stack and the three tensors are the attention's; the post norms and
        // scales sit with their sublayer; the per-expert norm is the router's, the shared expert's
        // norm the shared expert's.
        for qkv in [Qkv::Split, Qkv::Fused] {
            let read = read_with("ergo-spec-roles", "default", &keys(), &tensors(qkv))
                .expect("the small file reads");
            let role = |name: &str| {
                read.tensors
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .unwrap_or_else(|| panic!("{name} has a role"))
                    .role
            };
            assert_eq!(role("token_embd.weight"), Role::TokenEmbedding);
            assert_eq!(role("output.weight"), Role::Head);
            assert_eq!(role("blk.0.ffn_up.weight"), Role::DenseFfn);
            assert_eq!(role("blk.0.ffn_norm.weight"), Role::FfnNorm);
            assert_eq!(role("blk.0.ffn_resid_scale.weight"), Role::FfnNorm);
            assert_eq!(role("blk.0.post_ffw_norm.weight"), Role::FfnNorm);
            assert_eq!(role("blk.0.attn_norm.weight"), Role::Attention);
            assert_eq!(role("blk.0.post_attention_norm.weight"), Role::Attention);
            assert_eq!(role("blk.0.attn_resid_scale.weight"), Role::Attention);
            assert_eq!(role("blk.1.ffn_gate_inp.weight"), Role::Router);
            assert_eq!(role("blk.1.exp_probs_b.bias"), Role::Router);
            assert_eq!(role("blk.1.ffn_post_exp_norm.weight"), Role::Router);
            assert_eq!(role("blk.1.ffn_up_exps.weight"), Role::RoutedExperts);
            assert_eq!(role("blk.1.ffn_down_exps.weight"), Role::RoutedExperts);
            assert_eq!(role("blk.1.ffn_up_shexp.weight"), Role::SharedExpert);
            assert_eq!(role("blk.1.ffn_down_shexp.weight"), Role::SharedExpert);
            assert_eq!(role("blk.1.ffn_post_shexp_norm.weight"), Role::FfnNorm);
            assert_eq!(read.tensors.layers, 4);
            assert_eq!((read.tensors.experts, read.tensors.experts_used), (8, 2));
            match qkv {
                Qkv::Fused => {
                    assert_eq!(role("blk.0.attn_qkv.weight"), Role::Attention);
                    assert!(
                        read.defaults.iter().any(|l| l == "projections = fused (attn_qkv.weight: the q rows, then the k rows, then the v rows)"),
                        "{:?}",
                        read.defaults
                    );
                }
                Qkv::Split => {
                    for s in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                        assert_eq!(role(&format!("blk.0.{s}")), Role::Attention);
                    }
                }
            }
        }
        // The row's lines and the file's own, in order: the key defaults, the SentencePiece
        // pre-tokenizer, the row's typed rules, the file's spelling and the row's facts.
        let row = crate::arch::rules::row("ergo").expect("the ergo row");
        let read = read_with(
            "ergo-spec-defaults",
            "default",
            &keys(),
            &tensors(Qkv::Split),
        )
        .expect("the small file reads");
        let facts: Vec<String> = row.facts_lines().collect();
        let lines: Vec<&str> = read.defaults.iter().map(String::as_str).collect();
        assert_eq!(lines.len(), 6 + facts.len(), "{lines:#?}");
        assert!(lines[0].starts_with("rope.dimension_count = attention.key_length ("));
        assert_eq!(
            lines[1],
            "tokenizer.ggml.pre = llama (tokenizer.ggml.model llama; the file says Some(\"default\"))"
        );
        assert!(
            lines[2].starts_with("rope pairs = norm-tail ("),
            "{}",
            lines[2]
        );
        assert!(
            lines[3].starts_with("rope = where windowed ("),
            "{}",
            lines[3]
        );
        assert!(
            lines[4].starts_with("router norm = selected-sum ("),
            "{}",
            lines[4]
        );
        assert_eq!(
            lines[5],
            "projections = split (attn_q.weight, attn_k.weight, attn_v.weight)"
        );
        assert_eq!(&lines[6..], facts.as_slice());
        // Without the norm flag the kept scores are not renormalized and no divisor is recorded.
        let unnormalized = keys_at("expert_weights_norm", V::Bool(false));
        let read = read_with(
            "ergo-spec-norm-off",
            "default",
            &unnormalized,
            &tensors(Qkv::Split),
        )
        .expect("reads without the norm flag");
        let models::Ffn::Moe(moe) = &read.spec.layers[1].ffn else {
            panic!("layer 1 routes")
        };
        assert_eq!(moe.router.norm, RouterNorm::None);
        assert_eq!(
            moe.router.scale, 2.828_427,
            "the scale applies without the norm"
        );
        assert!(
            !read
                .defaults
                .iter()
                .any(|l| l.starts_with("router norm = "))
        );
        assert_eq!(read.defaults.len(), 5 + facts.len());
    }

    /// The coverage list of the small file names what the Ergo body runs at no width of its
    /// instances — the head of 8 values (the flashes, the q/k norms with and without the NORM
    /// pairs), the 8-expert top-2 router, a shared expert 16 wide — each layer that carries it, and
    /// never the body's own steps: the program, the per-expert output norm, the shared expert's
    /// output norm and the gated residual. Mutant: the body's gated-residual row dropped from
    /// `arch::ergo::coverage` names the residual on every layer.
    #[test]
    fn the_coverage_list_names_what_no_program_runs() {
        let read = read_with(
            "ergo-spec-coverage",
            "default",
            &keys(),
            &tensors(Qkv::Split),
        )
        .expect("reads");
        let list: Vec<String> = coverage::check(&read.spec, &read.tensors)
            .iter()
            .map(|u| format!("{:?} {}", u.layer, u.feature))
            .collect();
        for want in [
            "Some(0) per-head QK norm plus rope: head 8, NORM tail, 8 of 8 dims",
            "Some(0) GQA flash, head 8, group 2, window 16",
            "Some(1) router: sigmoid, 8 experts, top 2, with a selection bias",
            "Some(1) shared expert, ff 16",
            "Some(3) per-head QK norm, no rope: head 8",
        ] {
            assert!(list.iter().any(|l| l == want), "{want:?} not in {list:#?}");
        }
        for run in [
            "a layer program for ergo",
            "each routed expert's output normed",
            "the shared expert's output normed",
            "the gated residual",
        ] {
            assert!(
                !list.iter().any(|l| l.contains(run)),
                "{run:?} runs: {list:#?}"
            );
        }
    }
}
