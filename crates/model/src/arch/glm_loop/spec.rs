//! The `glm_loop` reader's [`ModelSpec`]. Every layer is latent attention: a query latent, one
//! cached row a position (the latent, and the roped key values beside it), the per-head
//! up-projections absorbed into the query, no gate and no sink, the positions picked by a top-k over
//! index keys projected from the layer input. A shared-indexer layer reads the latest full layer's
//! keys and list. The first layers are dense, every other routes by a sigmoid beside one shared
//! expert.
//!
//! The stored layers are [`ModelSpec::layers`]; the loop ([`models::LoopSpec`]) names the visits, a
//! cache slot each: the region's layers run twice on the same weights, each walk's output damped by
//! a scalar gate, and the second walk's attention reads the first walk's rows of the layer, by the
//! list the first walk read them by, beside a window of its own. The second walk runs no indexer,
//! so the layers after the region go on from the first walk's lists, which the description's
//! [`Source`]s, naming stored layers, say as they stand.
//!
//! The next-token layer is [`ModelSpec::mtp`]: a full indexer layer that routes.

use gguf::Split;
use models::shape::rules;
use models::{
    Act, Arch, ChatSpec, Ffn, IndexKeys, Latent, LatentOut, LatentUp, LayerSpec, LoopSpec, Mixer,
    ModelSpec, Moe, Need, OutGate, Residual, Rope, Router, Score, Selector, Shared, Source,
};

use super::hparams::Hparams;
use super::roles;
use crate::arch::coverage::{self, Available};
use crate::arch::rules::{ArchRules, ChatParsers};
use crate::arch::{Read, chat_from_template, chat_of, rules_of, spec_u32};
use crate::placement::PlacementError;
use crate::placement::accepts::Program;
use crate::placement::ctx::{CtxLimit, PastLimit, check_slot_ctx};

/// `tokenizer.ggml.pre`'s value, the pre-tokenizer the vocabulary's ids are made by.
const PRE: &str = "glm4";

/// What the glm_loop body runs that the common table ([`coverage::AVAILABLE`]) does not list for it,
/// a row a part, citing the owner of its shape: a width a kernel is built for is that width alone, a
/// width it takes in blocks is held to the block, so the cut's narrower dense and shared blocks pass
/// as the released file's do. The next-token layer is not the body's and no need names it.
pub const AVAILABLE: &[Available] = &[
    Available {
        programs: &[Program::GlmLoopBody],
        at: "gpu-glmloop/src/attn.rs over gpu/src/flash.rs (cached rows of 64 roped values and a \
             latent of 512), attn_k_b and attn_v_b as Q8_0 planes of whole 32-value blocks",
        runs: |n| match n {
            Need::Latent {
                latent: 512,
                rope: 64,
                up: LatentUp::Absorbed { qk, v },
            } => *qk > 0 && qk.is_multiple_of(32) && *v > 0 && v.is_multiple_of(32),
            Need::LatentPe { width } => *width == 64,
            _ => false,
        },
    },
    Available {
        programs: &[Program::GlmLoopBody],
        at: "gpu/src/indexer.rs HEADS x HEAD_DIM over gpu/src/index_key.rs's keys of the layer input",
        runs: |n| {
            matches!(
                n,
                Need::StreamIndex { heads: 32, d: 128 } | Need::IndexKeyFromInput
            )
        },
    },
    Available {
        programs: &[Program::GlmLoopBody],
        at: "gpu/src/route_body.rs sigmoid_256_8 and gpu-deepseek41/src/shared_routed.rs (the dense \
             and the ungated shared SwiGLU blocks)",
        runs: |n| match n {
            Need::Router(s) => (s.experts, s.top_k) == (256, 8) && s.rule == rules::BIASED_SIGMOID,
            Need::DenseFfn { .. } => true,
            _ => coverage::ungated_shared(n),
        },
    },
    Available {
        programs: &[Program::GlmLoopBody],
        at: "gpu-glmloop/src/step.rs (two walks, a gate each) over gpu/src/damp_gate.rs and \
             gpu/src/ring_list.rs",
        runs: |n| {
            matches!(
                n,
                Need::Loop { passes: 2 } | Need::LoopDamp | Need::LoopBanks { .. }
            )
        },
    },
];

/// `split`'s description and roles, and the facts the read took from elsewhere than a key.
pub fn read(split: &Split) -> Result<Read, PlacementError> {
    let hp = Hparams::read(split)?;
    let tensors = roles::classify(split, &hp)?;
    let rules = rules_of(split)?;
    let spec = spec_of(&hp, rules, chat(split, rules)?)?;
    Ok(Read {
        spec,
        tensors,
        defaults: hp.defaults,
        trust: crate::arch::TrustTier::Verified,
    })
}

/// `split`'s chat surface: the file's pre-tokenizer and template with the architecture's parsers. A
/// pre-tokenizer other than [`PRE`], or none, is refused by name.
fn chat(split: &Split, rules: &ArchRules) -> Result<ChatSpec, PlacementError> {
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

/// The description of the file `hp` was read from, with the architecture's row `rules` and the chat
/// surface `chat`.
pub fn spec_of(
    hp: &Hparams,
    rules: &ArchRules,
    chat: ChatSpec,
) -> Result<ModelSpec, PlacementError> {
    let layers = |range: std::ops::Range<usize>| {
        range
            .map(|l| layer_of(hp, rules, l))
            .collect::<Result<Vec<_>, _>>()
    };
    let region = &hp.region;
    Ok(ModelSpec {
        arch: Arch::GlmLoop,
        hidden: spec_u32("embedding_length", hp.n_embd)?,
        vocab: spec_u32("vocab_size", hp.n_vocab)?,
        ctx_train: spec_u32("context_length", hp.n_ctx)?,
        rms_eps: hp.rms_eps,
        layers: layers(0..hp.n_trunk)?,
        mtp: layers(hp.n_trunk..hp.n_trunk + hp.n_nextn)?,
        hc: None,
        engram: None,
        encoder: None,
        logit_epilogue: None,
        loop_: Some(LoopSpec {
            core_start: spec_u32("loop.start", region.start)?,
            core_end: spec_u32("loop.end", region.end)?,
            passes: spec_u32("loop.count", region.walks)?,
            gate_rank: None,
            damp: true,
            later_window: Some(spec_u32("attention.sliding_window", region.window)?),
        }),
        chat,
    })
}

/// Block `l`: its attention, and its feed-forward block by the dense lead.
fn layer_of(hp: &Hparams, rules: &ArchRules, l: usize) -> Result<LayerSpec, PlacementError> {
    let rope_dims = spec_u32("rope.dimension_count", hp.rope_dims)?;
    // A shared indexer layer reads the latest full layer's keys and list.
    let (keys, list) = match hp.list_layer(l) {
        own if own == l => (
            Source::Own(IndexKeys::FromInput {
                norm_eps: hp.idx_norm_eps,
            }),
            Source::Own(()),
        ),
        full => {
            let full = spec_u32("attention.indexer.types", full)?;
            (Source::From(full), Source::From(full))
        }
    };
    let mixer = Mixer::Latent(Latent {
        heads: spec_u32("attention.head_count", hp.n_head)?,
        q_lora: spec_u32("attention.q_lora_rank", hp.q_lora)?,
        latent: spec_u32("attention.kv_lora_rank", hp.kv_lora)?,
        up: LatentUp::Absorbed {
            qk: spec_u32("attention.key_length_mla", hp.head_k - hp.rope_dims)?,
            v: spec_u32("attention.value_length_mla", hp.head_v)?,
        },
        rope: Some(Rope {
            mode: rules.pairs,
            dims: rope_dims,
            base: hp.rope_base,
            yarn: None,
            factors: false,
        }),
        q_head_norm: false,
        ssmax: false,
        pe: rope_dims,
        cache: Source::Own(()),
        out_gate: OutGate::None,
        out: LatentOut::Plain,
        window: None,
        sinks: false,
        compress: None,
        select: Some(Selector::StreamTopK {
            heads: spec_u32("attention.indexer.head_count", hp.indexer_heads)?,
            d: spec_u32("attention.indexer.key_length", hp.indexer_d)?,
            k: spec_u32("attention.indexer.top_k", hp.indexer_top_k)?,
            keys,
            list,
            candidates: None,
        }),
    });
    Ok(LayerSpec {
        mixer,
        ffn: if l < hp.dense_lead {
            Ffn::Dense {
                ff: spec_u32("feed_forward_length", hp.dense_ff)?,
                act: rules.act(0.0),
            }
        } else {
            Ffn::Moe(routed(hp, rules)?)
        },
        residual: Residual::Plain,
        extras: Vec::new(),
    })
}

/// A routed layer's block.
fn routed(hp: &Hparams, rules: &ArchRules) -> Result<Moe, PlacementError> {
    let act: Act = rules.act(0.0);
    // The reader held the product to the shared stacks' own dims.
    let shared_ff = hp.n_shared * hp.expert_ff;
    Ok(Moe {
        experts: spec_u32("expert_count", hp.n_expert)?,
        top_k: spec_u32("expert_used_count", hp.n_used)?,
        expert_ff: spec_u32("expert_feed_forward_length", hp.expert_ff)?,
        latent: None,
        pre_exp_norm: false,
        post_exp_norm: None,
        sum_norm: false,
        act,
        router: Router {
            score: Score::Sigmoid,
            bias: true,
            norm: rules.router_norm,
            scale: hp.weights_scale,
            hash: false,
            groups: None,
        },
        shared: Some(Shared {
            ff: spec_u32(
                "expert_shared_count x expert_feed_forward_length",
                shared_ff,
            )?,
            act,
            sigmoid_gate: false,
            out_norm: None,
        }),
    })
}

/// For each visit of `spec` in run order ([`ModelSpec::visits`]), the visit whose top-k list and
/// index keys its attention reads: the first walk's visit of the layer the description names (the
/// layer itself where it runs an indexer, else the latest layer below it that does), on a second
/// walk too, which runs no indexer. A layer that picks no positions by a list reads its own visit.
#[must_use]
pub fn list_visits(spec: &ModelSpec) -> Vec<usize> {
    let visits = spec.visits();
    let first_walk = |layer: u32| {
        visits
            .iter()
            .position(|v| v.layer == layer && v.pass == 0)
            .expect("every layer of the trunk has a visit in the first walk")
    };
    visits
        .iter()
        .enumerate()
        .map(|(i, v)| match &spec.layers[v.layer as usize].mixer {
            Mixer::Latent(Latent {
                select: Some(Selector::StreamTopK { list, .. }),
                ..
            }) => match *list {
                Source::Own(()) => first_walk(v.layer),
                Source::From(full) => first_walk(full),
            },
            _ => i,
        })
        .collect()
}

/// For each visit of `spec` in run order, whether a list is joined with the later walk's window ahead of
/// its attention: a visit of a walk past the first whose list ([`list_visits`]) is not the one joined
/// last. The visits after it that read the same list share the joined one.
#[must_use]
pub fn list_joins(spec: &ModelSpec) -> Vec<bool> {
    let mut joined = None;
    spec.visits()
        .iter()
        .zip(list_visits(spec))
        .map(|(v, list)| v.pass > 0 && joined.replace(list) != Some(list))
        .collect()
}

/// The most positions a load of the file `spec` describes serves: its `ctx_train`. The indexer picks
/// `top_k` positions of any depth, so the trained context is the only bound; a context past it is
/// refused by name, never cut.
///
/// # Errors
/// [`PastLimit`] when `ctx` is past [`CtxLimit::limit`].
pub fn serve_ctx(ctx: u64, spec: &ModelSpec) -> Result<u64, PastLimit> {
    let bounds = CtxLimit {
        trained: u64::from(spec.ctx_train),
        kernel: None,
        verified: None,
    };
    check_slot_ctx(ctx, &bounds)
}

#[cfg(test)]
mod tests {
    use models::{ReasoningFormat, ToolFormat, Visit};

    use super::super::fixture::{cut_of, header};
    use super::*;
    use crate::arch::synthetic::V;

    fn released() -> ModelSpec {
        read(&header::file("spec", &header::released()))
            .expect("describes")
            .spec
    }

    /// The body runs the released file and the cut whole: no need of either is without a row. A
    /// third walk, an index head of another width and a router of another count are each listed.
    /// Mutant: a row of [`AVAILABLE`] dropped.
    #[test]
    fn the_body_runs_every_part_of_the_file() {
        let cut = cut_of(&header::released()).expect("cuts");
        for (tag, hp) in [("runs", header::released()), ("runs-cut", cut)] {
            let read = read(&header::file(tag, &hp)).expect("describes");
            assert_eq!(coverage::check(&read.spec, &read.tensors), [], "{tag}");
        }
        let covered = |need: Need| AVAILABLE.iter().any(|row| (row.runs)(&need));
        assert!(covered(Need::Loop { passes: 2 }));
        assert!(!covered(Need::Loop { passes: 3 }), "a third walk");
        assert!(
            !covered(Need::StreamIndex { heads: 64, d: 128 }),
            "64 heads"
        );
        assert!(!covered(Need::LatentPe { width: 128 }), "a wider rope row");
    }

    /// The released model is 78 stored layers and 106 visits, a cache slot each: layers 0..26 at
    /// slots 0..26, the loop's 28 layers at 26..54 and again at 54..82, the rest at 82..106. 103 of
    /// the visits route, 824 expert reads a token. Mutant: the loop's count dropped.
    #[test]
    fn the_trunk_is_a_hundred_and_six_visits() {
        let spec = released();
        let visits = spec.visits();
        assert_eq!(
            (spec.layers.len(), visits.len(), spec.mtp.len()),
            (78, 106, 1)
        );
        let at = |slot: usize| (visits[slot].layer, visits[slot].pass);
        assert_eq!(
            [at(25), at(26), at(53), at(54), at(81), at(82), at(105)],
            [
                (25, 0),
                (26, 0),
                (53, 0),
                (26, 1),
                (53, 1),
                (54, 0),
                (77, 0)
            ]
        );
        let routed = |v: &Visit| matches!(spec.layers[v.layer as usize].ffn, Ffn::Moe(_));
        assert_eq!(8 * visits.iter().filter(|v| routed(v)).count(), 824);
        assert_eq!(
            spec.loop_,
            Some(LoopSpec {
                core_start: 26,
                core_end: 54,
                passes: 2,
                gate_rank: None,
                damp: true,
                later_window: Some(128),
            })
        );
    }

    /// A visit reads the list of the latest full layer's first walk, on both walks of a loop layer:
    /// slot 54 (layer 26 again) reads slot 26's, slot 57 (layer 29) slot 26's, slot 81 (layer 53)
    /// slot 50's. No list crosses the loop's bounds, the layers there being full: slot 82 (layer 54)
    /// runs its own. Mutant: a second walk reading the list of a slot of its own walk.
    #[test]
    fn a_visit_reads_the_first_walks_list() {
        let lists = list_visits(&released());
        for (slot, list) in [
            (0, 0),
            (3, 2),
            (25, 22),
            (26, 26),
            (29, 26),
            (53, 50),
            (54, 26),
            (57, 26),
            (81, 50),
            (82, 82),
            (85, 82),
            (105, 102),
        ] {
            assert_eq!(lists[slot], list, "slot {slot}");
        }
        assert!((26..82).all(|slot| (26..54).contains(&lists[slot])));
        let own = (0..106).filter(|&slot| lists[slot] == slot).count();
        assert_eq!(own, 21, "the full layers, each once");
    }

    /// The second walk joins a list with its window once for each full layer of the loop, at that
    /// layer's own visit: seven times on the released file (layers 26, 30, .. 50, slots 54, 58, .. 78),
    /// once on the cut, whose loop keeps one full layer. No visit of a first walk joins. Mutant (red on
    /// the released file, green on the cut): a walk that joins at its first visit alone.
    #[test]
    fn the_second_walk_joins_a_list_for_each_full_layer() {
        let cut = cut_of(&header::released()).expect("cuts");
        let cut = read(&header::file("joins-cut", &cut))
            .expect("describes")
            .spec;
        for (tag, spec, want) in [
            (
                "released",
                released(),
                (54..82).step_by(4).collect::<Vec<_>>(),
            ),
            ("cut", cut, vec![4]),
        ] {
            let (joins, lists) = (list_joins(&spec), list_visits(&spec));
            let at: Vec<usize> = (0..joins.len()).filter(|&k| joins[k]).collect();
            assert_eq!(at, want, "{tag}");
            let visits = spec.visits();
            for k in at {
                assert_eq!(visits[lists[k]].layer, visits[k].layer, "{tag} slot {k}");
            }
        }
    }

    /// Each layer as the checkpoint runs it: the latent block's widths, the roped tail, the indexer
    /// a full layer owns and a shared one borrows, the dense lead, the routed block.
    #[test]
    fn a_layer_is_described_as_it_runs() {
        let spec = released();
        let latent = |l: &LayerSpec| match &l.mixer {
            Mixer::Latent(a) => a.clone(),
            other => panic!("{other:?}"),
        };
        for (l, layer) in spec.layers.iter().chain(&spec.mtp).enumerate() {
            let a = latent(layer);
            assert_eq!((a.heads, a.q_lora, a.latent, a.pe), (64, 2048, 512, 64));
            assert_eq!(a.up, LatentUp::Absorbed { qk: 192, v: 256 });
            assert_eq!(a.cache, Source::Own(()), "layer {l} writes its rows");
            let rope = a.rope.expect("every layer ropes");
            assert_eq!((rope.mode, rope.dims), (models::RopeMode::NormTail, 64));
            assert_eq!(rope.base.to_bits(), 8e6f32.to_bits());
            assert_eq!(matches!(layer.ffn, Ffn::Dense { ff: 12_288, .. }), l < 3);
        }
        let select = |l: usize| latent(spec.layers.get(l).unwrap_or(&spec.mtp[0])).select;
        let picks = |keys, list| {
            Some(Selector::StreamTopK {
                heads: 32,
                d: 128,
                k: 2048,
                keys,
                list,
                candidates: None,
            })
        };
        let own = picks(
            Source::Own(IndexKeys::FromInput { norm_eps: 1e-6 }),
            Source::Own(()),
        );
        assert_eq!(
            [select(0), select(26), select(78)],
            [own.clone(), own.clone(), own]
        );
        assert_eq!(select(3), picks(Source::From(2), Source::From(2)));
        assert_eq!(select(53), picks(Source::From(50), Source::From(50)));
        let Ffn::Moe(moe) = &spec.mtp[0].ffn else {
            panic!("the next-token layer routes");
        };
        assert_eq!((moe.experts, moe.top_k, moe.expert_ff), (256, 8, 2048));
        assert_eq!(moe.router.norm, models::RouterNorm::SelectedSum);
        assert_eq!(moe.router.scale.to_bits(), 2.5f32.to_bits());
        assert!(moe.router.bias && moe.latent.is_none());
        assert_eq!(moe.shared.as_ref().map(|s| s.ff), Some(2048));
    }

    /// The parsers are the family's, the template is the file's, and a pre-tokenizer other than the
    /// family's, or none, is refused by its key.
    #[test]
    fn the_chat_surface_is_the_files() {
        let hp = header::released();
        let chat = released().chat;
        assert_eq!(chat.pre, "glm4");
        assert_eq!(chat.tools, Some(ToolFormat::GlmXml));
        assert_eq!(chat.reasoning, Some(ReasoningFormat::THINK));
        for pre in [Some("llama-bpe"), None] {
            let global: Vec<(&str, V)> = pre
                .map(|p| ("tokenizer.ggml.pre", V::Str(p)))
                .into_iter()
                .collect();
            let split = header::open_with(
                "pre",
                &header::keys(&hp),
                &global,
                &header::tensors(&hp, &header::Q8),
            );
            let Err(e) = read(&split) else {
                panic!("{pre:?} read");
            };
            assert!(e.to_string().contains("tokenizer.ggml.pre"), "{e}");
        }
    }

    /// A context up to the trained one is served, one past it refused by name, never cut.
    #[test]
    fn the_context_is_bounded_by_the_trained_one() {
        let spec = released();
        assert_eq!(serve_ctx(1_048_576, &spec).expect("trained"), 1_048_576);
        assert!(serve_ctx(1_048_577, &spec).is_err());
    }

    /// The fixture's cut is eight visits over six layers, the loop's two read twice, and its lists
    /// stay inside each part.
    #[test]
    fn the_cut_fixture_is_eight_visits() {
        let cut = cut_of(&header::released()).expect("cuts");
        let spec = read(&header::file("cut-spec", &cut))
            .expect("describes")
            .spec;
        assert_eq!(
            (spec.layers.len(), spec.visits().len(), spec.mtp.len()),
            (6, 8, 1)
        );
        assert_eq!(list_visits(&spec), [0, 0, 2, 2, 2, 2, 6, 6]);
        let Ffn::Moe(moe) = &spec.layers[1].ffn else {
            panic!("layer 1 routes");
        };
        assert_eq!(
            (moe.expert_ff, moe.shared.as_ref().map(|s| s.ff)),
            (256, Some(256))
        );
    }
}
