use super::*;

/// The bytes of the released file's tensors, from its header.
const RELEASED_BYTES: usize = 1_704_230_480;

/// The keys [`read`] takes, as the released `config.json` holds them.
const CONFIG: &str = r#"{
  "model_type": "hy_v4_flash",
  "dfly_attn_post_proj_norm": true,
  "dfly_target_index_layer": [25, 29, 33, 37, 41],
  "dfly_mask_token_id": 120009,
  "dfly_context_local_window": null,
  "dfly_sample_from_anchor": true,
  "dfly_confidence_head_with_lc": true,
  "dfly_logit_correction_rank": 128,
  "dfly_enable_logit_correction": true,
  "dfly_logit_correction_intermediate_size": 3072,
  "dfly_num_hidden_layers": 5,
  "dfly_enable_confidence_head": true,
  "dfly_rms_norm_eps": 1e-05,
  "dfly_has_own_lm_head": false,
  "dfly_target_kv_layers": [25, 29, 33, 37, 41],
  "dfly_mlp_type": "dense",
  "dfly_attn_causal": true,
  "dfly_enable_hidden_correction": false,
  "dfly_logit_correction_num_slots": 7,
  "dfly_mtp_fusion": "fuse012",
  "dfly_target_index_topk": 2048,
  "dfly_enable_ihc": false,
  "dfly_intermediate_size": 9216,
  "dfly_block_size": 8,
  "text_config": {
    "hidden_size": 3072, "vocab_size": 120832, "q_lora_rank": 1024, "kv_lora_rank": 512,
    "qk_rope_head_dim": 64, "qk_nope_head_dim": 192, "v_head_dim": 256, "num_attention_heads": 32,
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000},
      "deepseek_sparse_attention": {"rope_theta": 10000000}
    }
  }
}"#;

fn sparse() -> Vec<bool> {
    (0..42).map(|l| l % 4 == 1).collect()
}

fn target(sparse: &[bool]) -> Target<'_> {
    Target {
        arch: TARGET,
        hidden: 3072,
        vocab: 120_832,
        top_k: 2048,
        sparse,
        names: &["Hy4.1-flash"],
    }
}

#[test]
fn the_released_config_states_the_released_file() {
    let d = read(CONFIG).expect("the released keys");
    assert_eq!(d.layers, [25, 29, 33, 37, 41]);
    assert_eq!((d.rows, d.mask_id, d.rope_base), (7, 120_009, 1e7));
    let t = tensors(&d);
    let bytes: usize = t.iter().map(|(_, s)| 2 * s.iter().product::<usize>()).sum();
    // The released file's header: its tensors, and the end of its data.
    assert_eq!((t.len(), bytes), (91, RELEASED_BYTES));
    fits(&d, &target(&sparse())).expect("its own target");
}

#[test]
fn another_form_is_refused_by_its_key() {
    for (from, to, names) in [
        (
            "\"dfly_sample_from_anchor\": true",
            "\"dfly_sample_from_anchor\": false",
            "dfly_sample_from_anchor",
        ),
        (
            "\"dfly_context_local_window\": null",
            "\"dfly_context_local_window\": 64",
            "dfly_context_local_window",
        ),
        (
            "\"dfly_attn_causal\": true",
            "\"dfly_attn_causal\": false",
            "dfly_attn_causal",
        ),
        ("\"fuse012\"", "\"fuse0\"", "dfly_mtp_fusion"),
        (
            "\"dfly_enable_ihc\": false",
            "\"dfly_enable_ihc\": true",
            "dfly_enable_ihc",
        ),
        (
            "\"dfly_has_own_lm_head\": false",
            "\"dfly_has_own_lm_head\": true",
            "dfly_has_own_lm_head",
        ),
        (
            "\"dfly_target_index_layer\": [25",
            "\"dfly_target_index_layer\": [21",
            "dfly_target_index_layer",
        ),
        (
            "\"dfly_logit_correction_num_slots\": 7",
            "\"dfly_logit_correction_num_slots\": 6",
            "num_slots",
        ),
        (
            "\"dfly_mask_token_id\": 120009",
            "\"dfly_mask_token_id\": 120832",
            "dfly_mask_token_id",
        ),
        (
            "\"model_type\": \"hy_v4_flash\"",
            "\"model_type\": \"hy_v4\"",
            "model_type",
        ),
    ] {
        let text = CONFIG.replace(from, to);
        assert_ne!(text, CONFIG, "{from}");
        let e = read(&text).expect_err(from).to_string();
        assert!(e.contains(names), "{from}: {e}");
    }
}

#[test]
fn another_target_is_refused_by_name() {
    let d = read(CONFIG).expect("the released keys");
    let s = sparse();
    let refused = |t: Target<'_>| fits(&d, &t).expect_err("another target").to_string();
    assert!(
        refused(Target {
            arch: "glm_moe_dsa",
            ..target(&s)
        })
        .contains("glm_moe_dsa")
    );
    assert!(
        refused(Target {
            hidden: 4096,
            ..target(&s)
        })
        .contains("hidden width")
    );
    assert!(
        refused(Target {
            vocab: 9,
            ..target(&s)
        })
        .contains("vocabulary")
    );
    assert!(
        refused(Target {
            top_k: 64,
            ..target(&s)
        })
        .contains("list width")
    );
    let mut dense = sparse();
    dense[33] = false;
    assert!(refused(target(&dense)).contains("layer 33"));
    assert!(refused(target(&s[..40])).contains("layer 41"));
}

/// The one fact that parts Hy4-flash from Hy4.1-flash, whose headers agree on every width: the
/// names of the released files, of a converted one and of a renamed one.
#[test]
fn a_target_of_another_release_is_told_by_its_name() {
    for (name, want) in [
        ("Hy4.1-flash", Some("4.1")),
        ("Hy4.1-flash-Q4_K_M-00001-of-00002.gguf", Some("4.1")),
        ("Hy4-flash-Q4_K_M-00001-of-00002.gguf", Some("4")),
        ("hy_v4_flash", Some("4")),
        ("Hy 4.1", Some("4.1")),
        ("tencent_Hy4.1-flash.", Some("4.1")),
        ("Hy4.", Some("4")),
        ("Huggingface", None),
        ("Bf16", None),
        ("hybrid-4", None),
        ("why4", None),
        ("한hy", None),
        ("", None),
    ] {
        assert_eq!(release(name), want, "{name}");
    }
    let s = sparse();
    let why = |names: &[&str]| {
        Target {
            names,
            ..target(&s)
        }
        .unpaired()
    };
    // Tencent's two files: the header names neither, the file does.
    assert_eq!(
        why(&["Bf16", "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"]),
        None
    );
    let e = why(&["Huggingface", "Hy4-flash-Q4_K_M-00001-of-00002.gguf"]).expect("another's");
    assert!(e.contains("state Hy4,"), "{e}");
    // The header's name goes first.
    assert_eq!(why(&["Hy4.1-flash", "hy4.gguf"]), None);
    let e = why(&["Bf16", "model.gguf"]).expect("names that say nothing");
    assert!(e.contains("state no Hy4 release,"), "{e}");
}

/// A draft of small widths, and its file with `edit` applied to the tensors it states.
fn file(edit: impl Fn(&mut Vec<(String, &'static str, Vec<usize>)>)) -> (Draft, Safetensors) {
    let mut d = read(CONFIG).expect("the released keys");
    (d.hidden, d.vocab, d.q_lora, d.latent, d.rope) = (6, 5, 4, 3, 2);
    (d.heads, d.nope, d.head_v, d.ff, d.rank, d.inter) = (2, 2, 3, 7, 2, 3);
    let mut t: Vec<_> = tensors(&d)
        .into_iter()
        .map(|(n, s)| (n, "BF16", s))
        .collect();
    edit(&mut t);
    let raw: Vec<Vec<u8>> = t
        .iter()
        .map(|(_, ty, s)| {
            let width = if *ty == "BF16" { 2 } else { 4 };
            vec![0; width * s.iter().product::<usize>()]
        })
        .collect();
    let rows: Vec<_> = t
        .iter()
        .zip(&raw)
        .map(|((n, ty, s), raw)| (n.as_str(), *ty, s.as_slice(), raw.as_slice()))
        .collect();
    let st = Safetensors::parse(safetensors::write(&rows)).expect("a file of the format");
    (d, st)
}

/// The file's tensors as [`file`] builds them: name, dtype word, shape.
type Stated = Vec<(String, &'static str, Vec<usize>)>;

#[test]
fn a_file_that_is_not_the_statements_is_refused_by_the_tensor() {
    let (d, st) = file(|_| {});
    check(&d, &st).expect("the statement's own file");
    let refused = |edit: &dyn Fn(&mut Stated)| {
        let (d, st) = file(edit);
        check(&d, &st).expect_err("another file").to_string()
    };
    let at = |t: &[(String, &'static str, Vec<usize>)], name: &str| {
        let i = t.iter().position(|(n, ..)| n.ends_with(name));
        i.expect("a stated tensor")
    };
    let e = refused(&|t| {
        let i = at(t, "2.self_attn.o_proj.weight");
        t.remove(i);
    });
    assert!(
        e.contains("2.self_attn.o_proj.weight") && e.contains("missing"),
        "{e}"
    );
    let e = refused(&|t| t.push((layer(5, "input_layernorm.weight"), "BF16", vec![6])));
    assert!(
        e.contains("5.input_layernorm.weight") && e.contains("not one"),
        "{e}"
    );
    let e = refused(&|t| {
        let i = at(t, "mtp_fusion.gate1");
        t[i].1 = "F32";
    });
    assert!(e.contains("mtp_fusion.gate1") && e.contains("F32"), "{e}");
    let e = refused(&|t| {
        let i = at(t, "mtp_fusion.eh_proj.weight");
        t[i].2 = vec![12, 6];
    });
    assert!(
        e.contains("mtp_fusion.eh_proj.weight") && e.contains("[12, 6]"),
        "{e}"
    );
}
