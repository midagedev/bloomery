//! NVIDIA Nemotron 3.5 Decision's description: Ministral 3's dense trunk as an encoder.
//!
//! The file's architecture is `mistral3`, the string of a family of generative models too. What
//! tells this one apart is `decision.type`, and the reader takes no other: a generative file is
//! refused by the key it lacks. Its trunk is the dense Llama one (`llama::{hparams, roles}`) with
//! three facts of its own: the rope is scaled by YaRN, `attention.causal` is false, and the queries
//! are scaled by their position ([`QueryScale`]). The readout token, the labels and the
//! temperatures are the decision crate's to read.

use gguf::{GgmlType, Split, Value};
use models::{Arch, EncoderSpec, Mixer, QueryScale};

use super::llama::{
    hparams::{Hparams, RopeMode},
    roles,
    spec::spec_of,
};
use super::mistrallarge4::{hparams::YarnKeys, spec::yarn};
use super::{
    Read, TrustTier, chat_from_template, finite_positive, meta_bool, meta_str, metadata, spec_u32,
};
use crate::placement::{PlacementError, Role};

/// `decision.type`'s value.
const DECISION_TYPE: &str = "nvidia-nemotron-decision";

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
/// does not claim them.
fn fp8_scale(split: &Split, name: &str, trunk: &dyn Fn(&str) -> roles::Claim) -> roles::Claim {
    let stem = name
        .strip_suffix(".input_scale")
        .or_else(|| name.strip_suffix(".scale"))?;
    let weight = format!("{stem}.weight");
    let (_, t) = split.find(&weight)?;
    if t.ty != GgmlType::F8E4M3 {
        return None;
    }
    trunk(&weight).map(|(_, layer)| (Role::Unread, layer))
}

#[cfg(test)]
mod tests {
    use models::{Act, Ffn, RopeMode as SpecRope};

    use super::*;
    use crate::arch::spec;
    use crate::arch::synthetic::{V, header_shaped};

    const E: u64 = 64;
    const FF: u64 = 96;

    /// The release's keys at a two-layer trunk of `E` values.
    fn keys() -> Vec<(&'static str, V)> {
        vec![
            ("block_count", V::U32(2)),
            ("context_length", V::U32(131_072)),
            ("embedding_length", V::U32(E as u32)),
            ("feed_forward_length", V::U32(FF as u32)),
            ("attention.head_count", V::U32(8)),
            ("attention.head_count_kv", V::U32(2)),
            ("attention.key_length", V::U32(16)),
            ("attention.value_length", V::U32(16)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
            ("attention.causal", V::Bool(false)),
            ("attention.temperature_scale", V::F32(0.1)),
            ("rope.dimension_count", V::U32(16)),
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

    fn tensors() -> Vec<(String, Vec<u64>)> {
        let mut t = vec![
            ("token_embd.weight".to_string(), vec![E, 2]),
            ("output_norm.weight".to_string(), vec![E]),
            ("output.weight".to_string(), vec![E, 2]),
        ];
        for l in 0..2 {
            for (stem, dims) in [
                ("attn_norm", vec![E]),
                ("attn_q", vec![E, 128]),
                ("attn_k", vec![E, 32]),
                ("attn_v", vec![E, 32]),
                ("attn_output", vec![128, E]),
                ("ffn_norm", vec![E]),
                ("ffn_gate", vec![E, FF]),
                ("ffn_up", vec![E, FF]),
                ("ffn_down", vec![FF, E]),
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
                    ff: FF as u32,
                    act: Act::SwiGlu { limit: None }
                }
            );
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
