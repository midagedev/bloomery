//! The `muse-glimmer` reader's [`ModelSpec`]. Every layer is grouped-query attention with a
//! per-head q/k norm and a projection-written output gate, roped on the sliding layers and NoPE
//! on the full ones (the Muse families' common attention, [`crate::arch::muse::Attention`]) over a
//! dense SwiGLU block. Both sublayers join the stream through their own weighted RMS norm at the
//! post-norm epsilon ([`Residual::Sandwich`], added at 1.0 each); the heads' outputs are not
//! normed before their gate ([`models::Gqa::o_norm`] is false); and the head scales then softcaps
//! its logits ([`models::LogitEpilogue`]). The embedding's weightless RMS norm before layer 0 is
//! the body's (the description has no field for it).
//!
//! The chat surface: the pre-tokenizer is `gpt-4o` (a checkpoint folder's vocabulary, which the
//! tokenizer runs as `minimax-m2`'s) or `inkling2` (Meta's GGUF), the file's own template, and
//! Muse's recipient-protocol tool parser.

use gguf::{Split, Value};
use models::{Act, Arch, ChatSpec, Ffn, LayerSpec, Mixer, ModelSpec, Residual, ToolFormat};

use super::hparams::Hparams;
use super::roles;
use crate::arch::muse::HeadOutputs;
use crate::arch::{Read, spec_u32, template_of};
use crate::placement::PlacementError;

/// `tokenizer.ggml.pre`'s values this family reads: a checkpoint folder's vocabulary
/// (`gpt-4o`) and Meta's GGUF (`inkling2`). The two split text alike on the id corpus the
/// tokenizer's `glimmer` pins hold; they differ on the rendering of the always-rendered
/// markers with `parse_special` off.
const PRES: [&str; 2] = ["gpt-4o", "inkling2"];

/// `split`'s description and roles.
pub fn read(split: &Split) -> Result<Read, PlacementError> {
    let hp = Hparams::read(split)?;
    let tensors = roles::classify(split, &hp)?;
    let spec = spec_of(&hp, chat(split)?)?;
    Ok(Read {
        spec,
        tensors,
        defaults: hp.defaults,
        trust: crate::arch::TrustTier::Verified,
    })
}

/// The file's tokenizer and template. The pre-tokenizer is one of [`PRES`]; another name, or
/// none, is refused by name.
fn chat(split: &Split) -> Result<ChatSpec, PlacementError> {
    let key = "tokenizer.ggml.pre";
    let pre = match split.value(key).map(Value::as_str) {
        Some(Some(pre)) if PRES.contains(&pre) => pre,
        None => {
            return Err(PlacementError::Metadata {
                key: key.to_string(),
                detail: "is absent".to_string(),
            });
        }
        Some(None) => {
            return Err(PlacementError::Metadata {
                key: key.to_string(),
                detail: "is not a string".to_string(),
            });
        }
        Some(Some(other)) => {
            return Err(PlacementError::Metadata {
                key: key.to_string(),
                detail: format!("is {other:?}, not one of {PRES:?}"),
            });
        }
    };
    Ok(ChatSpec {
        pre: pre.to_string(),
        template: template_of(split)?,
        tools: Some(ToolFormat::MuseSpark),
        reasoning: None,
    })
}

/// The description of the file `hp` was read from.
pub fn spec_of(hp: &Hparams, chat: ChatSpec) -> Result<ModelSpec, PlacementError> {
    let ff = spec_u32("feed_forward_length", hp.ff)?;
    let layer = |l: usize| -> Result<LayerSpec, PlacementError> {
        Ok(LayerSpec {
            mixer: Mixer::Gqa(hp.attn.gqa(
                l,
                hp.pairing.mode(),
                hp.rope_base,
                HeadOutputs::Plain,
            )?),
            ffn: Ffn::Dense {
                ff,
                act: Act::SwiGlu { limit: None },
            },
            residual: Residual::Sandwich {
                eps: hp.post_eps,
                add: [1.0, 1.0],
            },
            extras: Vec::new(),
        })
    };
    Ok(ModelSpec {
        arch: Arch::MuseGlimmer,
        hidden: spec_u32("embedding_length", hp.n_embd)?,
        vocab: spec_u32("vocab", hp.n_vocab)?,
        ctx_train: spec_u32("context_length", hp.n_ctx)?,
        rms_eps: hp.rms_eps,
        layers: (0..hp.n_layer).map(layer).collect::<Result<Vec<_>, _>>()?,
        mtp: Vec::new(),
        hc: None,
        engram: None,
        encoder: None,
        logit_epilogue: Some(hp.attn.epilogue()),
        chat,
        loop_: None,
    })
}

#[cfg(test)]
mod tests {
    use models::{Ffn, Mixer, Residual, RopeMode};

    use super::super::names;
    use crate::arch::coverage;
    use crate::arch::synthetic::{Ty, V};
    use crate::arch::{Arch, spec};

    /// Five layers, the fourth full: both window kinds and the transition between them. The
    /// geometry is the file's own but for the widths: head 128, four query heads over two KV
    /// heads, the window 2048, the sliding base 500000.
    const N: usize = 5;
    const SLIDING: [bool; N] = [true, true, true, false, true];
    const EMBD: u64 = 256;
    const HEADS: u64 = 4;
    const KV: u64 = 2;
    const HEAD: u64 = 128;
    const WINDOW: u32 = 2048;
    const FF: u64 = 512;
    const BASE: f32 = 5e5;

    /// The keys of Meta's GGUF (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`'s header): no
    /// `post_norm_epsilon`, no `rope.pairing`.
    fn keys() -> Vec<(&'static str, V)> {
        vec![
            ("block_count", V::U32(N as u32)),
            ("embedding_length", V::U32(EMBD as u32)),
            ("context_length", V::U32(128)),
            ("feed_forward_length", V::U32(FF as u32)),
            ("attention.head_count", V::U32(HEADS as u32)),
            ("attention.head_count_kv", V::U32(KV as u32)),
            ("attention.key_length", V::U32(HEAD as u32)),
            ("attention.value_length", V::U32(HEAD as u32)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
            ("attention.sliding_window", V::U32(WINDOW)),
            (
                "attention.sliding_window_pattern",
                V::Bools(SLIDING.to_vec()),
            ),
            ("rope.freq_base", V::F32(BASE)),
            ("rope.freq_base_swa", V::F32(BASE)),
            ("rope.dimension_count", V::U32(HEAD as u32)),
            ("logit_scale", V::F32(0.196_116_13)),
            ("final_logit_softcapping", V::F32(20.0)),
        ]
    }

    /// The keys the reader may find absent. Each records the default it takes, but the plain
    /// base: the fallback of the sliding one, it is read only where that is absent.
    const OPTIONAL: [&str; 4] = [
        "rope.freq_base",
        "rope.freq_base_swa",
        "rope.dimension_count",
        "post_norm_epsilon",
    ];

    /// One layer's 14 tensors, each at the type the file's own carries.
    fn layer(l: usize, out: &mut Vec<(String, Vec<u64>, Ty)>) {
        let (e, d, ff) = (EMBD, HEAD, FF);
        let (q, kv) = (HEADS * d, KV * d);
        for (stem, dims, ty) in [
            (names::ATTN_NORM, vec![e], Ty::F32),
            (names::ATTN_Q, vec![e, q], Ty::Q4K),
            (names::ATTN_K, vec![e, kv], Ty::Q4K),
            (names::ATTN_V, vec![e, kv], Ty::Q4K),
            (names::ATTN_Q_NORM, vec![d], Ty::F32),
            (names::ATTN_K_NORM, vec![d], Ty::F32),
            (names::ATTN_GATE, vec![e, q], Ty::Q4K),
            (names::ATTN_OUTPUT, vec![q, e], Ty::Q4K),
            (names::POST_ATTN_NORM, vec![e], Ty::F32),
            (names::FFN_NORM, vec![e], Ty::F32),
            (names::FFN_GATE, vec![e, ff], Ty::Q4K),
            (names::FFN_UP, vec![e, ff], Ty::Q4K),
            (names::FFN_DOWN, vec![ff, e], Ty::Q4K),
            (names::POST_FFW_NORM, vec![e], Ty::F32),
        ] {
            out.push((crate::arch::names::blk(l, stem), dims, ty));
        }
    }

    fn tensors() -> Vec<(String, Vec<u64>, Ty)> {
        let mut out = vec![
            (names::token_embd(), vec![EMBD, 2], Ty::Q4K),
            (names::output_norm(), vec![EMBD], Ty::F32),
            (names::output(), vec![EMBD, 2], Ty::Q4K),
        ];
        for l in 0..N {
            layer(l, &mut out);
        }
        out
    }

    const GLOBAL: [(&str, V); 2] = [
        ("tokenizer.ggml.pre", V::Str("inkling2")),
        ("tokenizer.chat_template", V::Str("{{ bos }}{{ messages }}")),
    ];

    fn load(
        tag: &str,
        kv: Vec<(&str, V)>,
        global: &[(&str, V)],
        tensors: &[(String, Vec<u64>, Ty)],
    ) -> Result<crate::arch::Read, String> {
        load_with(tag, "muse-glimmer", kv, global, tensors)
    }

    fn load_with(
        tag: &str,
        arch: &str,
        kv: Vec<(&str, V)>,
        global: &[(&str, V)],
        tensors: &[(String, Vec<u64>, Ty)],
    ) -> Result<crate::arch::Read, String> {
        let path = crate::arch::synthetic::header_typed(tag, arch, &kv, global, tensors);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let read = spec(&split).map_err(|e| e.to_string());
        let _ = std::fs::remove_file(&path);
        read
    }

    fn set_key(kv: &mut [(&str, V)], key: &str, value: V) {
        let row = kv.iter_mut().find(|(k, _)| *k == key).expect(key);
        row.1 = value;
    }

    /// What Meta's GGUF header reads as: the sliding layers rope in NORM pairs at the sliding
    /// base inside the window and the full ones are NoPE with no window; every layer norms q and
    /// k per head, gates its output by a projection of its own with no output norm, runs a dense
    /// SwiGLU block and joins both sublayers through their post-norms at 1e-8; the head's logits
    /// scale then softcap; the post-norm epsilon is the graph's constant and the pairing NORM,
    /// each taken as the default it is. A reader that ropes every layer, norms the heads' outputs,
    /// takes the residual plain or the post-norms at the block norm's epsilon, or states no logit
    /// epilogue, fails this.
    #[test]
    fn meta_s_header_reads_as_the_attention_the_graph_builds() {
        let read = load("glimmer-ok", keys(), &GLOBAL, &tensors()).expect("the header reads");
        let s = &read.spec;
        assert_eq!(s.arch, models::Arch::MuseGlimmer);
        assert_eq!((s.hidden, s.vocab, s.ctx_train), (EMBD as u32, 2, 128));
        assert_eq!(s.rms_eps, 1e-5);
        assert_eq!(s.layers.len(), N);
        assert!(s.mtp.is_empty() && s.hc.is_none() && s.engram.is_none() && s.encoder.is_none());
        assert!(s.loop_.is_none());
        for (l, layer) in s.layers.iter().enumerate() {
            let Mixer::Gqa(g) = &layer.mixer else {
                panic!("layer {l}: {:?}", layer.mixer);
            };
            if SLIDING[l] {
                assert_eq!(
                    (g.rope.mode, g.rope.dims, g.rope.base),
                    (RopeMode::NormTail, HEAD as u32, BASE),
                    "layer {l}"
                );
                assert_eq!(g.window, Some(WINDOW), "layer {l}");
            } else {
                assert_eq!(
                    (g.rope.mode, g.rope.dims, g.rope.base),
                    (RopeMode::None, 0, 0.0),
                    "layer {l}"
                );
                assert_eq!(g.window, None, "layer {l}");
            }
            assert!(g.rope.yarn.is_none() && !g.rope.factors, "layer {l}");
            assert_eq!(
                (g.heads, g.kv_heads, g.head_dim, g.value_dim),
                (HEADS as u32, KV as u32, HEAD as u32, HEAD as u32),
                "layer {l}"
            );
            assert!(g.qk_norm && !g.o_norm && g.out_gate == models::OutGate::Proj);
            assert!(g.select.is_none() && !g.sinks && g.value_scale.is_none());
            assert_eq!(
                layer.residual,
                Residual::Sandwich {
                    eps: 1e-8,
                    add: [1.0, 1.0]
                },
                "layer {l}"
            );
            assert_eq!(
                layer.ffn,
                Ffn::Dense {
                    ff: FF as u32,
                    act: models::Act::SwiGlu { limit: None }
                },
                "layer {l}"
            );
            assert!(layer.extras.is_empty());
        }
        assert_eq!(
            s.logit_epilogue,
            Some(models::LogitEpilogue {
                scale: 0.196_116_13,
                softcap: 20.0,
                cut: None,
            })
        );
        assert_eq!(s.chat.pre, "inkling2");
        assert_eq!(s.chat.tools, Some(models::ToolFormat::MuseSpark));
        assert!(s.chat.reasoning.is_none() && s.chat.template.is_some());
        assert_eq!(
            read.defaults,
            [
                "post_norm_epsilon = 1e-8 (the graph's constant, muse-glimmer.cpp)",
                "rope.pairing = norm (a GGUF's rows are NORM pairs: the converter un-permutes q \
                 and k)",
            ]
        );
        assert_eq!(read.tensors.layers, N);
        assert_eq!((read.tensors.experts, read.tensors.experts_used), (0, 0));
        assert_eq!(read.tensors.tensors.len(), tensors().len());
        let unread = super::super::hparams::unread_keys(&{
            let path = crate::arch::synthetic::header_typed(
                "glimmer-unread",
                "muse-glimmer",
                &keys(),
                &GLOBAL,
                &tensors(),
            );
            let split = gguf::Split::open(&path).expect("opens");
            let _ = std::fs::remove_file(&path);
            split
        });
        assert!(unread.is_empty(), "unread: {unread:?}");
    }

    /// The checkpoint folder's declaration: `rope.pairing = neox` ropes the sliding layers in the
    /// rotate-half layout, a `gpt-4o` vocabulary is read, the post-norm epsilon the folder states
    /// (`post_norm_eps`) is the residual's, and the sliding base is `rope.freq_base_swa` where the
    /// two bases differ. Mutant: a reader that takes NORM whatever the key says, or the base of
    /// `rope.freq_base`.
    #[test]
    fn a_folder_declares_neox_pairs_and_its_own_epsilon() {
        let mut kv = keys();
        set_key(&mut kv, "rope.freq_base_swa", V::F32(1e4));
        kv.push(("rope.pairing", V::Str("neox")));
        kv.push(("post_norm_epsilon", V::F32(1e-6)));
        let global = [
            ("tokenizer.ggml.pre", V::Str("gpt-4o")),
            ("tokenizer.chat_template", V::Str("{{ bos }}")),
        ];
        let read = load("glimmer-neox", kv, &global, &tensors()).expect("the header reads");
        assert_eq!(read.defaults, [] as [&str; 0]);
        assert_eq!(read.spec.chat.pre, "gpt-4o");
        for (l, layer) in read.spec.layers.iter().enumerate() {
            let Mixer::Gqa(g) = &layer.mixer else {
                panic!("layer {l}");
            };
            if SLIDING[l] {
                assert_eq!(
                    (g.rope.mode, g.rope.dims, g.rope.base),
                    (RopeMode::Neox, HEAD as u32, 1e4),
                    "layer {l}"
                );
            } else {
                assert_eq!(g.rope.mode, RopeMode::None, "layer {l}");
            }
            assert_eq!(
                layer.residual,
                Residual::Sandwich {
                    eps: 1e-6,
                    add: [1.0, 1.0]
                }
            );
        }
        // A pairing no reader here knows, or one of no string, is refused by name.
        for (value, want) in [
            (V::Str("gptj"), "is \"gptj\", not \"norm\" or \"neox\""),
            (V::U32(1), "is absent or not a string"),
        ] {
            let mut kv = keys();
            kv.push(("rope.pairing", value));
            let err = load("glimmer-pair", kv, &GLOBAL, &tensors()).expect_err("a pairing");
            assert!(err.contains("rope.pairing") && err.contains(want), "{err}");
        }
    }

    /// Each key the reader takes is required by name; the three the converted file may leave out
    /// are taken as defaults and the line that says so is recorded (the sliding base is
    /// `rope.freq_base`, the rope width the head, the post-norm epsilon the graph's constant).
    /// With the sliding base and the plain base both gone, the key is named.
    #[test]
    fn a_missing_key_is_named_and_the_defaults_are_recorded() {
        for (key, _) in keys() {
            let kv: Vec<_> = keys().into_iter().filter(|(k, _)| *k != key).collect();
            let read = load("glimmer-key", kv, &GLOBAL, &tensors());
            if OPTIONAL.contains(&key) {
                let read = read.unwrap_or_else(|e| panic!("{key} is optional: {e}"));
                assert_eq!(
                    read.defaults.iter().any(|d| d.starts_with(key)),
                    key != "rope.freq_base",
                    "{key}: {:?}",
                    read.defaults
                );
            } else {
                let err = read.expect_err(key);
                assert!(err.contains(key), "{key}: {err}");
            }
        }
        let kv: Vec<_> = keys()
            .into_iter()
            .filter(|(k, _)| !k.starts_with("rope.freq_base"))
            .collect();
        let err = load("glimmer-base", kv, &GLOBAL, &tensors()).expect_err("no base at all");
        assert!(err.contains("rope.freq_base"), "{err}");
    }

    /// A key of another value than the model's is refused by name: a nonpositive or non-finite
    /// float, a value length other than the key length, key heads that do not divide the query
    /// heads, a pattern of another length or of no bools, a rope width that is odd or past the
    /// head, and NORM pairs over less than the whole head.
    #[test]
    fn a_key_of_another_value_is_named() {
        for key in [
            "rope.freq_base_swa",
            "post_norm_epsilon",
            "logit_scale",
            "final_logit_softcapping",
            "attention.layer_norm_rms_epsilon",
        ] {
            for value in [0.0, -1.0, f32::NAN, f32::INFINITY] {
                let mut kv = keys();
                if key == "post_norm_epsilon" {
                    kv.push((key, V::F32(value)));
                } else {
                    set_key(&mut kv, key, V::F32(value));
                }
                let err = load("glimmer-float", kv, &GLOBAL, &tensors()).expect_err(key);
                assert!(err.contains(key), "{key}: {err}");
            }
        }
        for (key, value, want) in [
            (
                "attention.value_length",
                V::U32(64),
                "is 64, the key length 128",
            ),
            (
                "attention.head_count_kv",
                V::U32(3),
                "is 3 at layer 0 for 4 query heads",
            ),
            (
                "attention.sliding_window_pattern",
                V::Bools(vec![true; N - 1]),
                "has 4 values for 5 layers",
            ),
            (
                "attention.sliding_window_pattern",
                V::I32s(vec![1; N]),
                "has no bool at layer 0",
            ),
            ("attention.sliding_window", V::U32(0), "is 0"),
            ("feed_forward_length", V::U32(0), "is 0"),
        ] {
            let mut kv = keys();
            set_key(&mut kv, key, value);
            let err = load("glimmer-other", kv, &GLOBAL, &tensors()).expect_err(key);
            assert!(err.contains(key) && err.contains(want), "{key}: {err}");
        }
        // A rope width of the file's own is read: an odd one, or one past the head, is refused;
        // under NORM pairs a width short of the head is too (NEOX rotates its first `dims`).
        for dims in [127u32, 130] {
            let mut kv = keys();
            set_key(&mut kv, "rope.dimension_count", V::U32(dims));
            let err = load("glimmer-rot", kv, &GLOBAL, &tensors()).expect_err("a rope width");
            assert!(
                err.contains("rope.dimension_count")
                    && err.contains(&format!("is {dims}, for a head of 128")),
                "{err}"
            );
        }
        let mut kv = keys();
        set_key(&mut kv, "rope.dimension_count", V::U32(64));
        let err = load("glimmer-part", kv, &GLOBAL, &tensors()).expect_err("NORM, 64");
        assert!(
            err.contains("is 64, for a head of 128; NORM pairs run over the whole head"),
            "{err}"
        );
        let mut kv = keys();
        set_key(&mut kv, "rope.dimension_count", V::U32(64));
        kv.push(("rope.pairing", V::Str("neox")));
        let read = load("glimmer-part2", kv, &GLOBAL, &tensors()).expect("NEOX over 64 of 128");
        let Mixer::Gqa(g) = &read.spec.layers[0].mixer else {
            panic!("a GQA layer");
        };
        assert_eq!((g.rope.mode, g.rope.dims), (RopeMode::Neox, 64));
    }

    /// A scaled rope is refused by name, and the plain spellings (`none`, a factor of 1) are read:
    /// this reader runs the plain rope.
    #[test]
    fn a_scaled_rope_is_named() {
        let mut kv = keys();
        kv.push(("rope.scaling.type", V::Str("yarn")));
        let err = load("glimmer-yarn", kv, &GLOBAL, &tensors()).expect_err("yarn");
        assert!(err.contains("muse-glimmer.rope.scaling.type"), "{err}");
        let mut kv = keys();
        kv.push(("rope.scaling.factor", V::F32(4.0)));
        let err = load("glimmer-factor", kv, &GLOBAL, &tensors()).expect_err("factor");
        assert!(err.contains("muse-glimmer.rope.scaling.factor"), "{err}");
        let mut kv = keys();
        kv.push(("rope.scaling.type", V::Str("none")));
        kv.push(("rope.scaling.factor", V::F32(1.0)));
        load("glimmer-plain", kv, &GLOBAL, &tensors()).expect("the plain spellings");
    }

    /// A tensor missing is named with the count of the others, a tensor of other dims names its
    /// want, and a tensor no table holds is named. The head is its own matrix: a file with no
    /// `output.weight` is refused, not tied.
    #[test]
    fn a_tensor_missing_or_of_other_dims_is_named() {
        let mut t = tensors();
        t.retain(|(n, _, _)| n != "blk.1.post_attention_norm.weight");
        t.retain(|(n, _, _)| n != "blk.3.attn_gate.weight");
        let err = load("glimmer-gone", keys(), &GLOBAL, &t).expect_err("two tensors gone");
        assert!(
            err.contains("blk.1.post_attention_norm.weight")
                && err.contains("blk.3.attn_gate.weight")
                && err.contains("2 tensor(s) the model needs are missing"),
            "{err}"
        );
        let mut t = tensors();
        t.retain(|(n, _, _)| n != "output.weight");
        let err = load("glimmer-untied", keys(), &GLOBAL, &t).expect_err("no head");
        assert!(err.contains("output.weight"), "{err}");
        let mut t = tensors();
        let q = t
            .iter_mut()
            .find(|(n, _, _)| n == "blk.2.attn_gate.weight")
            .unwrap();
        q.1 = vec![EMBD, HEADS * 4];
        let err = load("glimmer-dims", keys(), &GLOBAL, &t).expect_err("attn_gate at other dims");
        assert!(
            err.contains("blk.2.attn_gate.weight")
                && err.contains(&format!("want [{EMBD}, {}]", HEADS * HEAD)),
            "{err}"
        );
        let mut t = tensors();
        t.push(("blk.0.attn_o_norm.weight".to_string(), vec![HEAD], Ty::F32));
        let err = load("glimmer-extra", keys(), &GLOBAL, &t).expect_err("an output norm");
        assert!(err.contains("attn_o_norm.weight"), "{err}");
    }

    /// A pre-tokenizer other than the two the family reads, or none, is refused by name.
    #[test]
    fn a_pre_tokenizer_other_than_the_two_is_named() {
        for global in [
            vec![("tokenizer.ggml.pre", V::Str("qwen2"))],
            vec![("tokenizer.ggml.chat_template", V::Str("x"))],
            vec![("tokenizer.ggml.pre", V::U32(4))],
        ] {
            let err = load("glimmer-pre", keys(), &global, &tensors()).expect_err("another pre");
            assert!(err.contains("tokenizer.ggml.pre"), "{err}");
        }
    }

    /// `muse-glimmer` is the one spelling; nearby strings are unknown, and a file that spells one
    /// is refused by the string it held. `muse-spark` stays its own family's.
    #[test]
    fn other_glimmer_strings_are_unknown() {
        assert_eq!(Arch::from_name("muse-glimmer").unwrap(), Arch::MuseGlimmer);
        assert_eq!(Arch::MuseGlimmer.name(), "muse-glimmer");
        assert_eq!(super::super::ARCH, "muse-glimmer");
        for arch in [
            "muse_glimmer",
            "muse-glimmer-1.5",
            "museglimmer",
            "muse-glimmer-text",
            "Muse-Glimmer",
        ] {
            assert!(Arch::from_name(arch).is_err(), "{arch} is known");
            let err = load_with(arch, arch, vec![], &[], &[]).expect_err(arch);
            assert_eq!(err, format!("unsupported architecture \"{arch}\""));
        }
        assert_eq!(Arch::from_name("muse-spark").unwrap(), Arch::MuseSpark);
    }

    /// No program runs the description yet (`program_of` is `None`, as lfm3's), so the coverage
    /// check lists the program itself and each part of it no other program's row covers, by name
    /// and layer (the sliding layers' windowed GQA with its rope'd QK norm, the full layer's
    /// plain GQA, the sandwich at its own epsilon); the file's pre-tokenizer is one the tokenizer
    /// runs. The list is what G3 closes. A part a program silently ran as another would be
    /// missing here; a pre-tokenizer alias removed from the tokenizer lists it.
    #[test]
    fn the_coverage_names_every_part_no_body_runs() {
        for pre in ["gpt-4o", "inkling2"] {
            let global = [
                ("tokenizer.ggml.pre", V::Str(pre)),
                ("tokenizer.chat_template", V::Str("{{ bos }}")),
            ];
            let read = load("glimmer-cov", keys(), &global, &tensors()).expect("reads");
            let items = coverage::check(&read.spec, &read.tensors);
            let has = |layer: Option<usize>, feature: &str| {
                items
                    .iter()
                    .any(|u| u.layer == layer && u.feature == feature)
            };
            let sandwich = "sandwich norms: each sublayer's output weight-normed at 0.00000001, \
                            then added scaled by [1.0, 1.0]";
            for (l, &sliding) in SLIDING.iter().enumerate() {
                let gqa = if sliding {
                    "GQA flash, head 128, group 2, window 2048"
                } else {
                    "GQA flash, head 128, group 2"
                };
                assert!(has(Some(l), gqa), "{l}: {items:?}");
                assert!(has(Some(l), sandwich), "{l}: {items:?}");
                assert_eq!(
                    has(
                        Some(l),
                        "per-head QK norm plus rope: head 128, NORM tail, 128 of 128 dims"
                    ),
                    sliding,
                    "{l}: {items:?}"
                );
            }
            assert!(has(None, "a layer program for muse-glimmer"), "{items:?}");
            assert!(
                !items.iter().any(|u| u.feature.starts_with("pre-tokenizer")),
                "{pre}: {items:?}"
            );
        }
    }
}
