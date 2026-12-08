//! Capability-driven GGUF fallback reader for unregistered standard Transformer
//! and Softmax-MoE architectures (`TrustTier::CapabilityMatched`).
//!
//! Only architectures listed in [`DIALECTS`] — whose RoPE pairing (`Norm` vs
//! `Neox`) is a known `llama.cpp` fact — are admitted here; unknown strings
//! remain [`crate::ModelError::UnknownArchitecture`]. Before delegating to the
//! strict dense (`llama`) or routed (`qwen3moe`) readers, every architectural
//! feature those readers do not model (sliding window, logit scaling or
//! softcapping, MLA, SSM, non-RMS LayerNorm, shared experts) is refused by key
//! and value. Every trunk tensor is still strictly classified with no catch-all.

use gguf::Split;

use super::llama::{hparams::RopeMode as LlamaRope, spec as llama_spec};
use super::qwen3moe::{hparams::RopeMode as MoeRope, spec as moe_spec};
use super::{Read, metadata, optional_usize, registry};
use crate::placement::PlacementError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pairing {
    Norm,
    Neox,
}

struct Dialect {
    arch: &'static str,
    rope: Pairing,
}

/// Standard GGUF architecture strings whose `llama.cpp` RoPE pairing is fixed
/// and whose dense GQA or plain Softmax-MoE trunk matches Bloomery's kernels.
const DIALECTS: &[Dialect] = &[
    // LLAMA_ROPE_TYPE_NORM (adjacent pairs 2i, 2i+1)
    Dialect {
        arch: "mistral",
        rope: Pairing::Norm,
    },
    Dialect {
        arch: "mixtral",
        rope: Pairing::Norm,
    },
    Dialect {
        arch: "yi",
        rope: Pairing::Norm,
    },
    Dialect {
        arch: "internlm2",
        rope: Pairing::Norm,
    },
    Dialect {
        arch: "smollm",
        rope: Pairing::Norm,
    },
    Dialect {
        arch: "codellama",
        rope: Pairing::Norm,
    },
    // LLAMA_ROPE_TYPE_NEOX (split halves i, i + dims/2)
    Dialect {
        arch: "qwen2moe",
        rope: Pairing::Neox,
    },
    Dialect {
        arch: "olmo",
        rope: Pairing::Neox,
    },
    Dialect {
        arch: "olmo2",
        rope: Pairing::Neox,
    },
    Dialect {
        arch: "starcoder2",
        rope: Pairing::Neox,
    },
    Dialect {
        arch: "falcon",
        rope: Pairing::Neox,
    },
    Dialect {
        arch: "gptneox",
        rope: Pairing::Neox,
    },
];

/// Attempt a capability-driven read for an unregistered `general.architecture`.
/// Returns `None` when the architecture is already in [`registry::ROWS`] or is
/// not a known dialect in [`DIALECTS`].
pub(crate) fn try_read(split: &Split) -> Option<Result<Read, PlacementError>> {
    let arch = split.architecture()?;
    if registry::row_of(arch).is_some() {
        return None;
    }
    let dialect = DIALECTS.iter().find(|d| d.arch == arch)?;
    Some(read_dialect(split, dialect))
}

fn read_dialect(split: &Split, dialect: &Dialect) -> Result<Read, PlacementError> {
    refuse_unsupported_features(split)?;
    let experts = optional_usize(split, "expert_count")?.unwrap_or(0);
    if experts == 0 {
        let pairing = match dialect.rope {
            Pairing::Norm => LlamaRope::Norm,
            Pairing::Neox => LlamaRope::Neox,
        };
        llama_spec::read_generic(split, pairing)
    } else {
        let pairing = match dialect.rope {
            Pairing::Norm => MoeRope::Norm,
            Pairing::Neox => MoeRope::Neox,
        };
        moe_spec::read_generic(split, pairing)
    }
}

/// Refuse GGUF metadata keys indicating architectural features not represented
/// by the generic dense GQA / plain Softmax-MoE readers.
fn refuse_unsupported_features(split: &Split) -> Result<(), PlacementError> {
    if let Some(w) = optional_usize(split, "attention.sliding_window")?
        && w > 0
    {
        return Err(metadata(
            split,
            "attention.sliding_window",
            format!("is {w}; generic capability reader does not model sliding windows"),
        ));
    }
    for key in [
        "logit_scale",
        "attention.scale",
        "residual_scale",
        "embedding_scale",
    ] {
        if let Some(v) = split.value(&split.arch_key(key))
            && v.as_f32().is_none_or(|s| (s - 1.0).abs() > f32::EPSILON)
        {
            return Err(metadata(
                split,
                key,
                format!("is {v:?}; generic capability reader requires unit {key}"),
            ));
        }
    }
    for key in ["final_logit_softcapping", "attn_logit_softcapping"] {
        if let Some(v) = split.value(&split.arch_key(key))
            && v.as_f32().is_none_or(|c| c != 0.0)
        {
            return Err(metadata(
                split,
                key,
                format!("is {v:?}; generic capability reader does not model logit softcapping"),
            ));
        }
    }
    for (key, what) in [
        ("attention.kv_lora_rank", "MLA latent KV"),
        ("ssm.state_size", "SSM/hybrid mixer"),
        ("expert_shared_count", "shared experts"),
    ] {
        if let Some(n) = optional_usize(split, key)?
            && n > 0
        {
            return Err(metadata(
                split,
                key,
                format!("is {n}; generic capability reader does not model {what}"),
            ));
        }
    }
    if split
        .value(&split.arch_key("attention.layer_norm_epsilon"))
        .is_some()
        && split
            .value(&split.arch_key("attention.layer_norm_rms_epsilon"))
            .is_none()
    {
        return Err(metadata(
            split,
            "attention.layer_norm_epsilon",
            "present without layer_norm_rms_epsilon; generic reader requires RMSNorm",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use gguf::Split;
    use models::{Ffn, Mixer, RopeMode};

    use crate::ModelError;
    use crate::arch::synthetic::{V, header_shaped};
    use crate::arch::{TrustTier, spec};

    const LAYERS: usize = 2;
    const E: u64 = 64;
    const FF: u64 = 128;
    const HEADS: u64 = 4;
    const KV: u64 = 2;
    const D: u64 = 16;
    const VOCAB: u64 = 32;

    fn dense_keys() -> Vec<(&'static str, V)> {
        vec![
            ("block_count", V::U32(LAYERS as u32)),
            ("context_length", V::U32(4096)),
            ("embedding_length", V::U32(E as u32)),
            ("vocab_size", V::U32(VOCAB as u32)),
            ("feed_forward_length", V::U32(FF as u32)),
            ("attention.head_count", V::U32(HEADS as u32)),
            ("attention.head_count_kv", V::U32(KV as u32)),
            ("attention.key_length", V::U32(D as u32)),
            ("attention.value_length", V::U32(D as u32)),
            ("rope.dimension_count", V::U32(D as u32)),
            ("rope.freq_base", V::F32(1_000_000.0)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
        ]
    }

    fn global_tok() -> Vec<(&'static str, V)> {
        vec![
            ("tokenizer.ggml.model", V::Str("gpt2")),
            ("tokenizer.ggml.pre", V::Str("qwen2")),
            ("tokenizer.chat_template", V::Str("{{ messages }}")),
        ]
    }

    fn dense_tensors() -> Vec<(String, Vec<u64>)> {
        let mut out = vec![
            ("token_embd.weight".to_string(), vec![E, VOCAB]),
            ("output_norm.weight".to_string(), vec![E]),
            ("output.weight".to_string(), vec![E, VOCAB]),
        ];
        for l in 0..LAYERS {
            for (name, dims) in [
                ("attn_norm", vec![E]),
                ("attn_q", vec![E, HEADS * D]),
                ("attn_k", vec![E, KV * D]),
                ("attn_v", vec![E, KV * D]),
                ("attn_output", vec![HEADS * D, E]),
                ("ffn_norm", vec![E]),
                ("ffn_gate", vec![E, FF]),
                ("ffn_up", vec![E, FF]),
                ("ffn_down", vec![FF, E]),
            ] {
                out.push((format!("blk.{l}.{name}.weight"), dims));
            }
        }
        out
    }

    fn moe_keys() -> Vec<(&'static str, V)> {
        vec![
            ("block_count", V::U32(LAYERS as u32)),
            ("context_length", V::U32(4096)),
            ("embedding_length", V::U32(E as u32)),
            ("vocab_size", V::U32(VOCAB as u32)),
            ("attention.head_count", V::U32(HEADS as u32)),
            ("attention.head_count_kv", V::U32(KV as u32)),
            ("attention.key_length", V::U32(D as u32)),
            ("attention.value_length", V::U32(D as u32)),
            ("rope.dimension_count", V::U32(D as u32)),
            ("rope.freq_base", V::F32(1_000_000.0)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
            ("expert_count", V::U32(8)),
            ("expert_used_count", V::U32(2)),
            ("expert_feed_forward_length", V::U32(FF as u32)),
        ]
    }

    fn moe_tensors(with_qk_norm: bool) -> Vec<(String, Vec<u64>)> {
        let mut out = vec![
            ("token_embd.weight".to_string(), vec![E, VOCAB]),
            ("output_norm.weight".to_string(), vec![E]),
            ("output.weight".to_string(), vec![E, VOCAB]),
        ];
        for l in 0..LAYERS {
            for (name, dims) in [
                ("attn_norm", vec![E]),
                ("attn_q", vec![E, HEADS * D]),
                ("attn_k", vec![E, KV * D]),
                ("attn_v", vec![E, KV * D]),
                ("attn_output", vec![HEADS * D, E]),
                ("ffn_norm", vec![E]),
                ("ffn_gate_inp", vec![E, 8]),
                ("ffn_gate_exps", vec![E, FF, 8]),
                ("ffn_up_exps", vec![E, FF, 8]),
                ("ffn_down_exps", vec![FF, E, 8]),
            ] {
                out.push((format!("blk.{l}.{name}.weight"), dims));
            }
            if with_qk_norm {
                out.push((format!("blk.{l}.attn_q_norm.weight"), vec![D]));
                out.push((format!("blk.{l}.attn_k_norm.weight"), vec![D]));
            }
        }
        out
    }

    fn read_synthetic(
        tag: &str,
        arch: &str,
        keys: &[(&str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> Result<crate::arch::Read, ModelError> {
        let path = header_shaped(tag, arch, keys, &global_tok(), tensors);
        let split = Split::open(&path).expect("open synthetic");
        let res = spec(&split);
        drop(split);
        let _ = std::fs::remove_file(&path);
        res
    }

    #[test]
    fn capability_matched_dense_and_moe_dialects_read_with_correct_rope_and_tier() {
        // Registered `llama` stays TrustTier::Verified.
        let verified = read_synthetic("gen-llama", "llama", &dense_keys(), &dense_tensors())
            .expect("registered llama reads");
        assert_eq!(verified.trust, TrustTier::Verified);

        // Unregistered dense `mistral` (NORM RoPE, no qk_norm) reads as CapabilityMatched.
        let mistral = read_synthetic("gen-mistral", "mistral", &dense_keys(), &dense_tensors())
            .expect("mistral reads via generic capability reader");
        assert_eq!(mistral.trust, TrustTier::CapabilityMatched);
        let Mixer::Gqa(g) = &mistral.spec.layers[0].mixer else {
            panic!("expected GQA");
        };
        assert_eq!((g.rope.mode, g.qk_norm), (RopeMode::NormTail, false));

        // Unregistered dense `olmo2` (NEOX RoPE, with qk_norm) reads as CapabilityMatched.
        let mut olmo_t = dense_tensors();
        for l in 0..LAYERS {
            olmo_t.push((format!("blk.{l}.attn_q_norm.weight"), vec![D]));
            olmo_t.push((format!("blk.{l}.attn_k_norm.weight"), vec![D]));
        }
        let olmo2 = read_synthetic("gen-olmo2", "olmo2", &dense_keys(), &olmo_t)
            .expect("olmo2 reads via generic capability reader");
        assert_eq!(olmo2.trust, TrustTier::CapabilityMatched);
        let Mixer::Gqa(g) = &olmo2.spec.layers[0].mixer else {
            panic!("expected GQA");
        };
        assert_eq!((g.rope.mode, g.qk_norm), (RopeMode::Neox, true));

        // Unregistered Softmax MoE `mixtral` (NORM RoPE, no qk_norm) reads as CapabilityMatched.
        let mixtral = read_synthetic("gen-mixtral", "mixtral", &moe_keys(), &moe_tensors(false))
            .expect("mixtral reads via generic capability reader");
        assert_eq!(mixtral.trust, TrustTier::CapabilityMatched);
        let Mixer::Gqa(g) = &mixtral.spec.layers[0].mixer else {
            panic!("expected GQA");
        };
        assert_eq!((g.rope.mode, g.qk_norm), (RopeMode::NormTail, false));
        let Ffn::Moe(m) = &mixtral.spec.layers[0].ffn else {
            panic!("expected MoE");
        };
        assert_eq!((m.experts, m.top_k), (8, 2));
    }

    #[test]
    fn generic_reader_strictly_refuses_unsupported_features_and_unknown_trunk_tensors() {
        // Every unsupported scalar/float/usize feature is refused by key name.
        for (key, val) in [
            ("attention.sliding_window", V::U32(4096)),
            ("logit_scale", V::F32(0.5)),
            ("attention.scale", V::F32(0.125)),
            ("residual_scale", V::F32(0.22)),
            ("embedding_scale", V::F32(12.0)),
            ("final_logit_softcapping", V::F32(30.0)),
            ("attn_logit_softcapping", V::F32(50.0)),
            ("attention.kv_lora_rank", V::U32(512)),
            ("ssm.state_size", V::U32(16)),
            ("expert_shared_count", V::U32(1)),
        ] {
            let mut k = dense_keys();
            k.push((key, val));
            let err = read_synthetic(
                &format!("gen-refuse-{key}"),
                "mistral",
                &k,
                &dense_tensors(),
            )
            .expect_err(key);
            assert!(err.to_string().contains(key), "{key}: {err}");
        }

        // LayerNorm without RMSNorm is refused by key name.
        let mut ln: Vec<(&str, V)> = dense_keys()
            .into_iter()
            .filter(|(k, _)| *k != "attention.layer_norm_rms_epsilon")
            .collect();
        ln.push(("attention.layer_norm_epsilon", V::F32(1e-5)));
        let err = read_synthetic("gen-ln", "mistral", &ln, &dense_tensors())
            .expect_err("LayerNorm refused");
        assert!(err.to_string().contains("layer_norm_epsilon"), "{err}");

        // Unknown trunk tensor is still refused by name.
        let mut bad_t = dense_tensors();
        bad_t.push(("blk.0.mystery.weight".to_string(), vec![E]));
        let err = read_synthetic("gen-bad-t", "mistral", &dense_keys(), &bad_t)
            .expect_err("unknown trunk tensor refused");
        assert!(err.to_string().contains("blk.0.mystery.weight"), "{err}");

        // Truly unknown architecture strings (and non-dialect smollm3/granite) return UnknownArchitecture.
        for arch in ["alien_arch_v9", "smollm3", "granite"] {
            let err = read_synthetic(
                &format!("gen-unk-{arch}"),
                arch,
                &dense_keys(),
                &dense_tensors(),
            )
            .expect_err(arch);
            assert!(
                matches!(err, ModelError::UnknownArchitecture(ref s) if s == arch),
                "{arch}: {err:?}"
            );
        }
    }
}
