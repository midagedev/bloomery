//! NVIDIA Nemotron 3.5 Decision's description: Ministral 3's dense trunk as an encoder.
//!
//! The file's architecture is `mistral3`, the string of a family of generative models too. What
//! tells this one apart is `decision.type`, and the reader takes no other: a generative file is
//! refused by the key it lacks. Its trunk is the dense Llama one (`llama::{hparams, roles}`) with
//! three facts of its own: the rope is scaled by YaRN, `attention.causal` is false, and the queries
//! are scaled by their position ([`QueryScale`]). The readout token, the labels and the
//! temperatures are the decision crate's to read.

use gguf::{GgmlType, Split, Value};
use models::{Arch, EncoderSpec, Mixer, Need, QueryScale, RopeMode as SpecRope};

use super::coverage::Available;
use super::llama::{
    hparams::{Hparams, RopeMode},
    roles,
    spec::spec_of,
};
use super::mistrallarge4::{hparams::YarnKeys, spec::yarn};
use super::{
    Read, TrustTier, chat_from_template, finite_positive, meta_bool, meta_str, metadata, spec_u32,
};
use crate::placement::accepts::Program;
use crate::placement::{PlacementError, Role};

/// `decision.type`'s value.
const DECISION_TYPE: &str = "nvidia-nemotron-decision";

/// What the encoder (`crates/gpu-nemotron-decision`) runs of a description, each row citing its
/// owner.
pub const AVAILABLE: &[Available] = &[
    Available {
        programs: &[Program::NemotronDecisionBody],
        at: "gpu/src/flash_gqa_prefill.rs enqueue_g4 (every key; four query heads a key head)",
        runs: |n| {
            matches!(
                n,
                Need::Bidirectional {
                    head: 128,
                    group: 4,
                    reach: None
                }
            )
        },
    },
    Available {
        programs: &[Program::NemotronDecisionBody],
        at: "gpu/src/rope_norm.rs enqueue_rope_norm_append (the NORM pairs of head 128, no q/k norm)",
        runs: |n| {
            matches!(
                n,
                Need::QkRope {
                    qk_norm: false,
                    head: 128,
                    mode: SpecRope::NormTail,
                    dims: 128
                }
            )
        },
    },
    Available {
        programs: &[Program::NemotronDecisionBody],
        at: "gpu/src/elem.rs enqueue_swiglu between gpu/src/site.rs gemm launches",
        runs: |n| matches!(n, Need::DenseFfn { ff } if ff.is_multiple_of(256)),
    },
    Available {
        programs: &[Program::NemotronDecisionBody],
        at: "gpu-nemotron-decision/src/lib.rs Dims::chunks (one factor a launch, in the flash's scale)",
        runs: |n| matches!(n, Need::QueryScale { .. }),
    },
];

/// `split`'s description, tensor roles and the defaults the key reads took.
pub fn read(split: &Split) -> Result<Read, PlacementError> {
    decision_keys(split)?;
    let mut hp = Hparams::read_scaled(split, RopeMode::Norm)?;
    let keys = YarnKeys::read(split, &mut hp.defaults)?;
    let query_scale = QueryScale {
        beta: finite_positive(split, "attention.temperature_scale")?,
        every: spec_u32("rope.scaling.original_context_length", keys.orig_ctx)?,
    };
    let tensors = roles::classify_and(split, &hp, |name, trunk| fp8_scale(split, name, trunk))?;
    let chat = chat_from_template(split)?;
    let mut spec = spec_of(Arch::NemotronDecision, &hp, &tensors, chat)?;
    for layer in &mut spec.layers {
        if let Mixer::Gqa(g) = &mut layer.mixer {
            g.rope.yarn = Some(yarn(&keys));
        }
    }
    spec.encoder = Some(EncoderSpec {
        reach: vec![None; spec.layers.len()],
        per_layer: None,
        proj: Vec::new(),
        embed_scale: false,
        value_norm: false,
        post_norms: false,
        layer_scale: false,
        query_scale: Some(query_scale),
    });
    Ok(Read {
        spec,
        tensors,
        defaults: hp.defaults,
        trust: TrustTier::Verified,
    })
}

/// `decision.type` is this model's and `attention.causal` is false, both in the file.
fn decision_keys(split: &Split) -> Result<(), PlacementError> {
    let kind = "decision.type";
    match split.value(&split.arch_key(kind)).map(Value::as_str) {
        Some(Some(DECISION_TYPE)) => {}
        Some(_) => {
            let other = meta_str(split, kind)?;
            let detail = format!("is {other:?}; this reader reads {DECISION_TYPE:?}");
            return Err(metadata(split, kind, detail));
        }
        None => {
            return Err(metadata(
                split,
                kind,
                format!(
                    "is not in the file: of the `mistral3` models only the decision encoder \
                     ({DECISION_TYPE:?}) is read, no generative one"
                ),
            ));
        }
    }
    let causal = "attention.causal";
    if meta_bool(split, causal)? {
        return Err(metadata(
            split,
            causal,
            "is true; the decision encoder attends both ways",
        ));
    }
    Ok(())
}

/// The role of the scales a converter writes beside an F8_E4M3 projection: `<stem>.scale`, which
/// the values are multiplied by, and `<stem>.input_scale`, which no load reads (the activations
/// are quantized from their own blocks). ggml's type has no scale of its own, so the common table
/// does not claim them. The token table and the head are decoded on the host, which reads no scale,
/// so one beside them is left to the refusal.
fn fp8_scale(split: &Split, name: &str, trunk: &dyn Fn(&str) -> roles::Claim) -> roles::Claim {
    let stem = name
        .strip_suffix(".input_scale")
        .or_else(|| name.strip_suffix(".scale"))?;
    let weight = format!("{stem}.weight");
    let (_, t) = split.find(&weight)?;
    if t.ty != GgmlType::F8E4M3 {
        return None;
    }
    trunk(&weight)
        .filter(|(_, layer)| layer.is_some())
        .map(|(_, layer)| (Role::Unread, layer))
}

#[cfg(test)]
mod tests {
    use models::{Act, Ffn};

    use super::*;
    use crate::arch::spec;
    use crate::arch::synthetic::{V, header_shaped};

    /// A trunk's hidden width, ff width, query heads, key heads and head width.
    type Widths = [u64; 5];
    const SMALL: Widths = [64, 96, 8, 2, 16];
    const RELEASE: Widths = [4096, 14_336, 32, 8, 128];

    /// The release's keys at a small two-layer trunk.
    fn keys() -> Vec<(&'static str, V)> {
        keys_of(SMALL)
    }

    fn tensors() -> Vec<(String, Vec<u64>)> {
        tensors_of(SMALL)
    }

    fn keys_of(w: Widths) -> Vec<(&'static str, V)> {
        let [e, ff, heads, kv, head] = w.map(|n| u32::try_from(n).expect("a width"));
        vec![
            ("block_count", V::U32(2)),
            ("context_length", V::U32(131_072)),
            ("embedding_length", V::U32(e)),
            ("feed_forward_length", V::U32(ff)),
            ("attention.head_count", V::U32(heads)),
            ("attention.head_count_kv", V::U32(kv)),
            ("attention.key_length", V::U32(head)),
            ("attention.value_length", V::U32(head)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
            ("attention.causal", V::Bool(false)),
            ("attention.temperature_scale", V::F32(0.1)),
            ("rope.dimension_count", V::U32(head)),
            ("rope.freq_base", V::F32(5e6)),
            ("rope.scaling.type", V::Str("yarn")),
            ("rope.scaling.factor", V::F32(16.0)),
            ("rope.scaling.original_context_length", V::U32(16_384)),
            ("rope.scaling.yarn_beta_fast", V::F32(32.0)),
            ("rope.scaling.yarn_beta_slow", V::F32(1.0)),
            ("rope.scaling.yarn_log_multiplier", V::F32(1.0)),
            ("decision.type", V::Str(DECISION_TYPE)),
            ("vocab_size", V::U32(2)),
        ]
    }

    fn tensors_of([e, ff, heads, kv, head]: Widths) -> Vec<(String, Vec<u64>)> {
        let (q, kv) = (heads * head, kv * head);
        let mut t = vec![
            ("token_embd.weight".to_string(), vec![e, 2]),
            ("output_norm.weight".to_string(), vec![e]),
            ("output.weight".to_string(), vec![e, 2]),
        ];
        for l in 0..2 {
            for (stem, dims) in [
                ("attn_norm", vec![e]),
                ("attn_q", vec![e, q]),
                ("attn_k", vec![e, kv]),
                ("attn_v", vec![e, kv]),
                ("attn_output", vec![q, e]),
                ("ffn_norm", vec![e]),
                ("ffn_gate", vec![e, ff]),
                ("ffn_up", vec![e, ff]),
                ("ffn_down", vec![ff, e]),
            ] {
                t.push((format!("blk.{l}.{stem}.weight"), dims));
            }
        }
        t
    }

    fn read_of(
        tag: &str,
        keys: &[(&str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> Result<Read, String> {
        let path = header_shaped(
            &format!("nemotron-decision-{tag}"),
            "mistral3",
            keys,
            &[("tokenizer.ggml.pre", V::Str("pixtral"))],
            tensors,
        );
        let split = Split::open(&path).map_err(|e| e.to_string())?;
        let read = spec(&split).map_err(|e| e.to_string());
        drop(split);
        std::fs::remove_file(&path).expect("remove the synthetic header");
        read
    }

    /// The registry reads the string as the encoder: every layer attends every key, its rope the
    /// file's YaRN at net magnitude 1 in pairs, and the queries' scale starts at the original
    /// context.
    #[test]
    fn the_decision_file_reads_as_an_encoder() {
        let read = read_of("reads", &keys(), &tensors()).expect("the header reads");
        assert_eq!(read.spec.arch, Arch::NemotronDecision);
        let encoder = read.spec.encoder.expect("an encoder");
        assert_eq!(encoder.reach, vec![None, None]);
        let scale = encoder.query_scale.expect("the queries' scale");
        assert_eq!((scale.beta, scale.every), (0.1, 16_384));
        for layer in &read.spec.layers {
            let Mixer::Gqa(g) = &layer.mixer else {
                panic!("{layer:?}");
            };
            assert_eq!((g.heads, g.kv_heads, g.head_dim), (8, 2, 16));
            assert_eq!((g.rope.mode, g.rope.dims), (SpecRope::NormTail, 16));
            assert!(!g.qk_norm && g.window.is_none());
            let y = g.rope.yarn.expect("the file's YaRN");
            assert_eq!(
                (y.factor, y.orig_ctx, y.beta_fast, y.beta_slow, y.magnitude),
                (16.0, 16_384, 32.0, 1.0, 1.0)
            );
            assert_eq!(
                layer.ffn,
                Ffn::Dense {
                    ff: 96,
                    act: Act::SwiGlu { limit: None }
                }
            );
        }
    }

    /// The encoder runs every part of the release's description, and of one at widths its kernels
    /// are not built for the check names the attention.
    #[test]
    fn the_release_is_covered() {
        let missing = |tag, w| {
            let read = read_of(tag, &keys_of(w), &tensors_of(w)).expect("the header reads");
            crate::arch::coverage::check(&read.spec, &read.tensors)
                .into_iter()
                .map(|u| u.feature)
                .collect::<Vec<_>>()
        };
        // The header's tensors are f32, which no projection reads; its shape is what is checked.
        let shapes = |tag, w| {
            let mut all = missing(tag, w);
            all.retain(|f| !f.starts_with("f32 "));
            all
        };
        assert_eq!(shapes("covered", RELEASE), Vec::<String>::new());
        let small = shapes("uncovered", SMALL).join("; ");
        assert!(
            small.contains("bidirectional GQA flash, head 16"),
            "{small}"
        );
    }

    /// The published GGUFs (NVFP4 and FP8 with a scale beside each, Q4_K_M, Q3_K_M) read whole and
    /// leave the encoder nothing it does not run. The files are their headers, the rest a hole.
    #[test]
    #[ignore = "reads $BLOOMERY_DATA/nemotron-decision/headers"]
    fn the_published_files_are_covered() {
        let data = std::env::var("BLOOMERY_DATA").expect("BLOOMERY_DATA");
        for name in ["parasite6-nvfp4", "dbirks-q4km", "prithiv-q3km"] {
            let path = format!("{data}/nemotron-decision/headers/{name}.gguf");
            let split = Split::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let read = spec(&split).unwrap_or_else(|e| panic!("{path}: {e}"));
            let missing = crate::arch::coverage::check(&read.spec, &read.tensors);
            assert!(missing.is_empty(), "{path}: {missing:?}");
        }
    }

    /// A generative file, another decision model, a causal one, another scaling and a missing
    /// query scale are refused, each naming its key.
    #[test]
    fn another_mistral3_file_is_refused_by_its_key() {
        for (tag, key, value) in [
            ("generative", "decision.type", None),
            ("other", "decision.type", Some(V::Str("another"))),
            ("number", "decision.type", Some(V::U32(1))),
            ("causal", "attention.causal", Some(V::Bool(true))),
            ("no-causal", "attention.causal", None),
            ("linear", "rope.scaling.type", Some(V::Str("linear"))),
            ("no-scale", "attention.temperature_scale", None),
        ] {
            let mut kv = keys();
            kv.retain(|(k, _)| *k != key);
            kv.extend(value.map(|v| (key, v)));
            let error = read_of(tag, &kv, &tensors()).expect_err(tag);
            assert!(error.contains(&format!("mistral3.{key}")), "{tag}: {error}");
        }
    }

    /// A scale beside a projection whose type is not F8_E4M3 belongs to no table, and the file is
    /// refused naming it.
    #[test]
    fn a_scale_beside_another_type_is_refused() {
        let mut t = tensors();
        t.push(("blk.0.attn_q.scale".to_string(), vec![1]));
        let error = read_of("scale", &keys(), &t).expect_err("an f32 projection has no scale");
        assert!(error.contains("blk.0.attn_q.scale"), "{error}");
    }
}
