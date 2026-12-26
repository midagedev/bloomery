use gguf::quant::dequant_row;
use hf::quant_config::Config;
use serde_json::json;

use super::*;
use crate::folder::{self, Keep};
use crate::test_support::{Entries, temp_dir, tokenizer, write_folder};

/// The counts of a model of this shape, as its config spells them.
pub(super) struct Shape {
    layers: usize,
    /// The latent layers; the others are delta ones.
    latent: fn(usize) -> bool,
    /// Each layer's activation bound.
    clamp: fn(usize) -> u32,
    clamp_shared: fn(usize) -> u32,
    dense: usize,
    hidden: usize,
    vocab: usize,
    heads: usize,
    kda_head: usize,
    q_lora: usize,
    kv_lora: usize,
    nope: usize,
    rope: usize,
    sections: [usize; 3],
    v_head: usize,
    index_heads: usize,
    index_dim: usize,
    top_k: usize,
    dense_ff: usize,
    expert_ff: usize,
    shared_ff: usize,
    experts: usize,
    used: usize,
    groups: [usize; 2],
}

/// Ling 3.3 Flash.
pub(super) const REAL: Shape = Shape {
    layers: 72,
    latent: |l| l % 8 == 7,
    clamp: |l| if l < 64 { 0 } else { 10 },
    clamp_shared: |l| if l < 64 { 0 } else { 10 },
    dense: 4,
    hidden: 4096,
    vocab: 157_184,
    heads: 64,
    kda_head: 128,
    q_lora: 1536,
    kv_lora: 512,
    nope: 128,
    rope: 64,
    sections: [8, 12, 12],
    v_head: 128,
    index_heads: 32,
    index_dim: 128,
    top_k: 2048,
    dense_ff: 10_240,
    expert_ff: 1280,
    shared_ff: 1280,
    experts: 512,
    used: 8,
    groups: [8, 4],
};

/// A model small enough to write: a dense and a routed layer of each kind, whole scale blocks a row,
/// and the last block of the key latent's rows a partial one; the last layer's routed experts and its
/// shared one clamp at different bounds.
pub(super) const TOY: Shape = Shape {
    layers: 4,
    latent: |l| l % 2 == 1,
    clamp: |l| if l < 3 { 0 } else { 10 },
    clamp_shared: |l| if l < 3 { 0 } else { 7 },
    dense: 2,
    hidden: 256,
    vocab: 8,
    heads: 2,
    kda_head: 64,
    q_lora: 128,
    kv_lora: 128,
    nope: 10,
    rope: 8,
    sections: [1, 1, 2],
    v_head: 64,
    index_heads: 3,
    index_dim: 24,
    top_k: 8,
    dense_ff: 384,
    expert_ff: 128,
    shared_ff: 256,
    experts: 4,
    used: 1,
    groups: [2, 1],
};

/// The config of a model of `s`, in the checkpoint's own spelling.
pub(super) fn config(s: &Shape) -> Json {
    let limits = |of: fn(usize) -> u32| (0..s.layers).map(of).collect::<Vec<u32>>();
    let kinds: Vec<u32> = (0..s.layers).map(|l| u32::from(!(s.latent)(l))).collect();
    let mut text = json!({
        "num_hidden_layers": s.layers, "hidden_size": s.hidden, "intermediate_size": s.dense_ff,
        "eos_token_id": 2, "pad_token_id": 2, "first_k_dense_replace": s.dense,
        "max_position_embeddings": 1_048_576, "moe_intermediate_size": s.expert_ff,
        "num_experts_per_tok": s.used, "num_attention_heads": s.heads, "q_lora_rank": s.q_lora,
        "kv_lora_rank": s.kv_lora, "qk_nope_head_dim": s.nope, "qk_rope_head_dim": s.rope,
        "v_head_dim": s.v_head, "num_experts": s.experts, "num_key_value_heads": s.heads,
        "rope_theta": 20_000_000, "rms_norm_eps": 1e-6, "head_dim": s.kda_head,
        "vocab_size": s.vocab, "partial_rotary_factor": 0.5, "router_dtype": "fp32",
    });
    let switches = json!({
        "moe_router_enable_expert_bias": true, "routed_scaling_factor": 2.5,
        "n_group": s.groups[0], "topk_group": s.groups[1], "use_qk_norm": true,
        "score_function": "sigmoid", "moe_shared_expert_intermediate_size": s.shared_ff,
        "layer_group_size": kinds, "group_norm_size": 1, "linear_silu": true,
        "rotary_dim": s.rope, "use_mla_nope": false, "short_conv_kernel_size": 4,
        "gated_attention_proj_granularity_type": "head_wise", "no_kda_lora": true,
        "kda_safe_gate": true, "kda_lower_bound": -5.0, "norm_topk_prob": true,
        "expert_swiglu_limit_list": limits(s.clamp),
        "share_expert_swiglu_limit_list": limits(s.clamp_shared),
    });
    let more = json!({
        "use_attention_residual": false, "attention_residual_block_size": 0,
        "attn_res_split_attn_mlp": false, "use_power_adaptive_activation": false,
        "power_adaptive_m": 2.5, "use_latent_moe": false, "latent_moe_scale_factor": 4.0,
        "latent_moe_route_on_latent": false, "index_n_heads": s.index_heads,
        "index_head_dim": s.index_dim, "index_topk": s.top_k, "index_compress_ratio": 4,
        "index_weighted_pooling": true, "index_k_norm_type": "LayerNorm",
        "index_k_norm_eps": 1e-6, "indexer_rope_interleave": true, "hidden_act": "silu",
        "use_qkv_bias": false, "use_bias": false, "embedding_dropout": 0.0,
        "attention_dropout": 0.0, "output_dropout": 0.0, "num_nextn_predict_layers": 0,
        "mtp_loss_scaling_factor": 0, "initializer_range": 0.02, "use_cache": true,
        "max_window_layers": 20, "num_shared_experts": 1, "output_router_logits": false,
        "scoring_func": "sigmoid", "seq_aux": true, "topk_method": "noaux_tc",
        "qk_head_dim": s.nope + s.rope, "rope_interleave": true, "tie_word_embeddings": false,
        "model_type": "bailing_hybrid", "rope_scaling": null, "mrope_section": s.sections,
        "use_interleaved_frame_timestamp": true,
    });
    let object = text.as_object_mut().unwrap();
    for part in [switches, more] {
        object.extend(part.as_object().unwrap().clone());
    }
    // The checkpoint's own list: whole module names, and one pattern of the experts' container.
    let mut kept: Vec<String> = [
        "model.visual",
        "linear_proj",
        "lm_head",
        "model.word_embeddings",
        r"^model\.layers\.[0-9]+\.mlp\.experts$",
    ]
    .map(String::from)
    .to_vec();
    for l in 0..s.layers {
        let mut keep = |rest: &str| kept.push(format!("model.layers.{l}.{rest}"));
        if (s.latent)(l) {
            keep("attention.indexer");
            keep("attention.g_proj");
        } else {
            keep("attention.b_proj");
        }
        if l >= s.dense {
            keep("mlp.gate");
        }
    }
    json!({
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "transformers_version": "5.12.1", "tie_word_embeddings": false,
        "norm_query_embeds": false, "image_token_id": 5, "video_token_id": 5,
        "vision_start_token_id": 5, "vision_end_token_id": 5, "video_start_token_id": 5,
        "video_end_token_id": 5, "dtype": "bfloat16", "vision_config": {"depth": 27},
        "auto_map": {"AutoConfig": "configuration_bailing_moe_v3_3.BailingMoeV3VLConfig"},
        "text_config": text,
        "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3",
            "quant_method": "fp8", "weight_block_size": [128, 128],
            "modules_to_not_convert": kept},
    })
}

/// The tensors a folder of `config` stores, by its map's own table.
fn stored(config: &Json) -> Entries {
    Checkpoint::parse(config).unwrap().stored().unwrap().tensors
}

fn plan(config: &Json, entries: &Entries) -> Result<folder::Planning<Step>, folder::Error> {
    folder::plan_tensors(
        &Checkpoint::parse(config)?,
        &Config::parse(config, None).unwrap(),
        entries,
        false,
        Keep::Source,
    )
}

fn refusal(config: &Json, entries: &Entries) -> String {
    match plan(config, entries) {
        Ok(_) => panic!("planned, where a refusal was expected"),
        Err(e) => e.to_string(),
    }
}

/// The released config's table is the released folder: the tensors and the bytes of the text model in
/// the headers of `inclusionAI/Ling-3.3-flash`'s 53 shards (211,321 tensors and 566,654,500,960 bytes,
/// less the 333 and 903,107,040 of the vision tower and its projector), each FP8 weight beside its
/// scales. It plans into the tensors llama.cpp's converter writes, dims included.
#[test]
fn the_real_config_is_the_real_folder_s_table() {
    let config = config(&REAL);
    let entries = stored(&config);
    let bytes: usize = entries
        .iter()
        .map(|(_, d, s)| d.size() * s.iter().product::<usize>())
        .sum();
    assert_eq!(
        (entries.len(), bytes),
        (211_321 - 333, 566_654_500_960 - 903_107_040)
    );
    let p = plan(&config, &entries).unwrap();
    let dims: BTreeMap<&str, (&[u64], u32)> = p
        .planned
        .iter()
        .map(|t| (t.decl.name.as_str(), (&t.decl.dims[..], t.decl.type_id)))
        .collect();
    let f32 = GgmlType::F32.as_u32();
    let bf16 = GgmlType::BF16.as_u32();
    let fp8 = GgmlType::FP8_B128.as_u32();
    for (name, want, ty) in [
        ("token_embd.weight", &[4096, 157_184][..], bf16),
        ("output.weight", &[4096, 157_184], bf16),
        ("output_norm.weight", &[4096], f32),
        ("blk.0.attn_q.weight", &[4096, 8192], fp8),
        ("blk.0.ssm_conv1d_k.weight", &[4, 1, 8192, 1], f32),
        ("blk.0.ssm_f_a.weight", &[4096, 8192], fp8),
        ("blk.0.ssm_g_a.weight", &[4096, 8192], fp8),
        ("blk.0.ssm_beta.weight", &[4096, 64], bf16),
        ("blk.0.ssm_a", &[1, 64], f32),
        ("blk.0.ssm_dt.bias", &[8192], f32),
        ("blk.0.ssm_norm.weight", &[128], f32),
        ("blk.0.attn_output.weight", &[8192, 4096], fp8),
        ("blk.3.ffn_down.weight", &[10_240, 4096], fp8),
        ("blk.7.attn_q_a.weight", &[4096, 1536], fp8),
        ("blk.7.attn_q_b.weight", &[1536, 12_288], fp8),
        ("blk.7.attn_kv_a_mqa.weight", &[4096, 576], fp8),
        ("blk.7.attn_k_b.weight", &[128, 512, 64], bf16),
        ("blk.7.attn_v_b.weight", &[512, 128, 64], bf16),
        ("blk.7.attn_gate.weight", &[4096, 64], bf16),
        ("blk.7.indexer.attn_q_b.weight", &[1536, 4096], f32),
        ("blk.7.indexer.attn_k.weight", &[4096, 128], f32),
        ("blk.7.indexer.proj.weight", &[4096, 32], f32),
        ("blk.7.indexer.k_norm.bias", &[128], f32),
        ("blk.7.indexer_compressor_gate.weight", &[4096, 128], f32),
        ("blk.7.indexer_compressor_ape.weight", &[128, 4], f32),
        ("blk.71.ffn_gate_inp.weight", &[4096, 512], f32),
        ("blk.71.exp_probs_b.bias", &[512], f32),
        ("blk.71.ffn_gate_exps.weight", &[4096, 1280, 512], fp8),
        ("blk.71.ffn_down_exps.weight", &[1280, 4096, 512], fp8),
        ("blk.71.ffn_up_shexp.weight", &[4096, 1280], fp8),
    ] {
        assert_eq!(dims.get(name), Some(&(want, ty)), "{name}");
    }
    // A delta layer's fifteen or a latent one's eighteen, two norms with them; a routed block's eight
    // or a dense one's three; the model level's three.
    assert_eq!(dims.len(), 63 * 15 + 9 * 18 + 68 * 8 + 4 * 3 + 3);
}

/// Every type and shape the map plans is one the family's reader takes: the table of types, and the
/// layer's dims of the reader's own statement of the released file.
#[test]
fn the_planned_types_are_the_reader_s() {
    let config = config(&REAL);
    let p = plan(&config, &stored(&config)).unwrap();
    for t in &p.planned {
        let stem = match t.decl.name.strip_prefix("blk.") {
            Some(rest) => rest.split_once('.').unwrap().1,
            None => &t.decl.name,
        };
        let types = gguf::arch::bailingmoe3::allowed_types(stem)
            .unwrap_or_else(|| panic!("{} is no stem of the reader", t.decl.name));
        assert!(
            types.iter().any(|ty| ty.as_u32() == t.decl.type_id),
            "{} is of type {}",
            t.decl.name,
            t.decl.type_id
        );
    }
}

/// The header's keys of the released config, each by its name, type and value: the ones llama.cpp's
/// converter writes of it.
#[test]
fn the_real_config_makes_the_header_s_keys() {
    let map = Checkpoint::parse(&config(&REAL)).unwrap();
    let keys: BTreeMap<String, Value> = trunk::header(ARCH, &map.keys).into_iter().collect();
    let u = Value::U32;
    let per_layer = |f: &dyn Fn(usize) -> Value| Value::Array((0..72).map(f).collect());
    let clamp = per_layer(&|l| Value::F32(if l < 64 { 0.0 } else { 10.0 }));
    let want: BTreeMap<String, Value> = [
        ("block_count", u(72)),
        ("context_length", u(1_048_576)),
        ("embedding_length", u(4096)),
        ("feed_forward_length", u(10_240)),
        ("attention.head_count", u(64)),
        (
            "attention.head_count_kv",
            per_layer(&|l| Value::I32(i32::from(l % 8 == 7))),
        ),
        ("rope.freq_base", Value::F32(2e7)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("expert_count", u(512)),
        ("expert_used_count", u(8)),
        ("expert_group_count", u(8)),
        ("expert_group_used_count", u(4)),
        ("expert_gating_func", u(2)),
        ("attention.key_length", u(576)),
        ("attention.value_length", u(128)),
        ("vocab_size", u(157_184)),
        ("ssm.conv_kernel", u(4)),
        ("kda.head_dim", u(128)),
        ("kda.safe_gate", Value::Bool(true)),
        ("kda.gate_lower_bound", Value::F32(-5.0)),
        ("attention.q_lora_rank", u(1536)),
        ("attention.kv_lora_rank", u(512)),
        ("rope.dimension_count", u(64)),
        ("attention.key_length_mla", u(192)),
        ("attention.value_length_mla", u(128)),
        ("attention.indexer.head_count", u(32)),
        ("attention.indexer.key_length", u(128)),
        ("attention.indexer.top_k", u(2048)),
        ("attention.indexer.kpool", u(4)),
        ("attention.indexer.kpool_select_tail", Value::Bool(true)),
        ("attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("expert_feed_forward_length", u(1280)),
        ("expert_shared_feed_forward_length", u(1280)),
        ("expert_shared_count", u(1)),
        ("leading_dense_block_count", u(4)),
        ("expert_weights_scale", Value::F32(2.5)),
        ("expert_weights_norm", Value::Bool(true)),
        ("swiglu_clamp_exp", clamp.clone()),
        ("swiglu_clamp_shexp", clamp),
        (
            "rope.dimension_sections",
            Value::Array([8, 12, 12, 0].map(Value::I32).to_vec()),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (format!("bailingmoe3.{k}"), v))
    .chain([(
        "general.architecture".to_string(),
        Value::String("bailingmoe3".into()),
    )])
    .collect();
    assert_eq!(keys, want);
}

/// The routed experts' limits and the shared one's each make their own key.
#[test]
fn each_limit_list_makes_its_own_key() {
    let map = Checkpoint::parse(&config(&TOY)).unwrap();
    let keys: BTreeMap<String, Value> = trunk::header(ARCH, &map.keys).into_iter().collect();
    for (key, last) in [("swiglu_clamp_exp", 10.0), ("swiglu_clamp_shexp", 7.0)] {
        let want = Value::Array([0.0, 0.0, 0.0, last].map(Value::F32).to_vec());
        assert_eq!(keys[&format!("bailingmoe3.{key}")], want, "{key}");
    }
}

/// The bytes of the toy folder's tensor `i` of `dtype` and `n` values: E4M3 codes of every
/// exponent, F32 values of many mantissa bits around the checkpoint's scales, and BF16 ones no two
/// neighbours share.
pub(super) fn bytes(i: usize, dtype: Dtype, n: usize) -> Vec<u8> {
    let at = |j: usize| j * 37 + i * 11;
    match dtype {
        Dtype::F8E4M3 => (0..n)
            .map(|j| (at(j) % 256) as u8)
            .map(|b| if b & 0x7f == 0x7f { b ^ 1 } else { b })
            .collect(),
        Dtype::Bf16 => (0..n)
            .flat_map(|j| (0x3c00 + (at(j) % 1021) as u16).to_le_bytes())
            .collect(),
        Dtype::F32 => (0..n)
            .flat_map(|j| ((at(j) % 97) as f32 * 0.013_7 + 0.001).to_le_bytes())
            .collect(),
        other => panic!("{other:?}"),
    }
}

/// The toy folder on disk, opened as the quantizer's `--hf` source: every kind of made tensor against
/// values computed here from the stored bytes: an FP8 weight's E4M3 value times its 128×128 block's
/// scale, the roped rows of `q_b` and `kv_a` as halves, `w_kc` and `w_vc` transposed a head,
/// `+exp(A_log)`, the experts stacked by id, and the vision tower left out. FAIL-first: with
/// [`How::Matrix`] for either roped matrix, `NegExp`'s sign, or a head not transposed, the tensor's
/// assertion fails.
#[test]
fn the_toy_folder_s_values_reach_the_quantizer_in_the_file_s_layout() {
    let config = config(&TOY);
    let mut entries = stored(&config);
    for name in ["model.visual.blocks.0.attn.proj.bias", "linear_proj.0.bias"] {
        entries.push((name.into(), Dtype::Bf16, vec![4]));
    }
    let tensors: Vec<_> = entries
        .iter()
        .enumerate()
        .map(|(i, (name, dtype, shape))| {
            let data = bytes(i, *dtype, shape.iter().product());
            (name.clone(), dtype.name(), shape.clone(), data)
        })
        .collect();
    let dir = temp_dir("ling33-source");
    write_folder(&dir, &tensors, &config, &tokenizer("bailingmoe2"));
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"do_sample":true,"temperature":1.0,"top_k":20,"top_p":0.95}"#,
    )
    .unwrap();
    let source = crate::quantize_source::open(&quantize::cli::HfInput {
        dir: dir.clone(),
        arch: None,
        drop: vec![],
        shard_gib: 48,
    })
    .unwrap();
    assert_eq!(source.architecture(), Some("bailingmoe3"));
    assert_eq!(
        source.value("tokenizer.ggml.pre"),
        Some(&Value::String("bailingmoe2".into()))
    );
    // The publisher's sampling defaults, which the server starts each request from.
    assert_eq!(
        gguf::sampling::General::read_with(|key| source.value(key)).unwrap(),
        gguf::sampling::General {
            temp: Some(1.0),
            top_k: Some(20),
            top_p: Some(0.95),
            ..Default::default()
        }
    );
    let decl: BTreeMap<String, (GgmlType, Vec<u64>, u64)> = source
        .tensors()
        .into_iter()
        .map(|(_, t)| (t.name, (t.ty, t.dims, t.nbytes)))
        .collect();
    assert!(
        decl.keys()
            .all(|n| !n.contains("visual") && !n.contains("linear_proj"))
    );
    let made = |name: &str| -> Vec<f32> {
        let (ty, dims, nbytes) = &decl[name];
        let mut out = vec![0f32; dims.iter().product::<u64>() as usize];
        let data = source.read(name, 0..*nbytes).unwrap();
        dequant_row(*ty, &data, &mut out).unwrap();
        out
    };
    let raw = |name: &str| &tensors.iter().find(|t| t.0 == name).unwrap().3;
    let f32_at =
        |name: &str, i: usize| f32::from_le_bytes(raw(name)[i * 4..i * 4 + 4].try_into().unwrap());
    let bf16_at = |name: &str, i: usize| {
        let b = &raw(name)[i * 2..i * 2 + 2];
        f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
    };
    // The value of a stored FP8 weight at `[row, col]`: its byte times its block's scale.
    let fp8 = |name: &str, cols: usize, row: usize, col: usize| -> f32 {
        let b = raw(name)[row * cols + col];
        let (exp, man) = (i32::from(b >> 3 & 15), f32::from(b & 7));
        let v = match exp {
            0 => man * 2f32.powi(-9),
            _ => (1.0 + man / 8.0) * 2f32.powi(exp - 7),
        };
        let v = if b & 0x80 == 0 { v } else { -v };
        let at = row / 128 * (cols / 128) + col / 128;
        v * f32_at(&format!("{name}_scale_inv"), at)
    };
    let grid = |rows: usize, cols: usize, at: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
        (0..rows)
            .flat_map(|r| (0..cols).map(move |c| at(r, c)))
            .collect()
    };
    let s = &TOY;
    let hf = |b: usize, rest: &str| format!("model.layers.{b}.{rest}");

    // As stored: a weight, and a stack's experts in id order.
    let name = hf(0, "attention.f_proj.weight");
    let d = s.heads * s.kda_head;
    let want = grid(d, s.hidden, &|r, c| fp8(&name, s.hidden, r, c));
    assert_eq!(made("blk.0.ssm_f_a.weight"), want);
    let mut want = vec![];
    for x in 0..s.experts {
        let name = hf(3, &format!("mlp.experts.{x}.down_proj.weight"));
        want.extend(grid(s.hidden, s.expert_ff, &|r, c| {
            fp8(&name, s.expert_ff, r, c)
        }));
    }
    assert_eq!(made("blk.3.ffn_down_exps.weight"), want);

    // The roped rows: of each head's last `rope` rows, the pairs' first values, then their second.
    let half = |head: usize, r: usize| {
        let (h, at) = (r / head * head, r % head);
        let fixed = head - s.rope;
        if at < fixed {
            return r;
        }
        let at = at - fixed;
        h + fixed + at % (s.rope / 2) * 2 + at / (s.rope / 2)
    };
    for (rest, to, head, rows, cols) in [
        (
            "q_b_proj",
            "attn_q_b",
            s.nope + s.rope,
            s.heads * (s.nope + s.rope),
            s.q_lora,
        ),
        (
            "kv_a_proj_with_mqa",
            "attn_kv_a_mqa",
            s.kv_lora + s.rope,
            s.kv_lora + s.rope,
            s.hidden,
        ),
    ] {
        let name = hf(1, &format!("attention.{rest}.weight"));
        let want = grid(rows, cols, &|r, c| fp8(&name, cols, half(head, r), c));
        assert_eq!(made(&format!("blk.1.{to}.weight")), want, "{rest}");
    }

    // The heads transposed: ggml's row of `attn_k_b` is the head's key values at one latent channel.
    for (rest, to, rows, cols) in [
        ("w_kc", "attn_k_b", s.nope, s.kv_lora),
        ("w_vc", "attn_v_b", s.kv_lora, s.v_head),
    ] {
        let name = hf(3, &format!("attention.{rest}"));
        let want: Vec<f32> = (0..s.heads)
            .flat_map(|h| {
                grid(cols, rows, &|c, r| {
                    bf16_at(&name, (h * rows + r) * cols + c)
                })
            })
            .collect();
        assert_eq!(made(&format!("blk.3.{to}.weight")), want, "{rest}");
    }

    // The rates, the convolutions and the indexer.
    let name = hf(2, "attention.A_log");
    let want: Vec<f32> = (0..s.heads)
        .map(|h| f64::from(f32_at(&name, h)).exp() as f32)
        .collect();
    assert_eq!(made("blk.2.ssm_a"), want);
    assert_eq!(decl["blk.2.ssm_a"].1, [1, s.heads as u64]);
    let name = hf(2, "attention.k_conv1d.weight");
    let want: Vec<f32> = (0..d * 4).map(|i| bf16_at(&name, i)).collect();
    assert_eq!(made("blk.2.ssm_conv1d_k.weight"), want);
    for (rest, to, n) in [
        (
            "wq_b.weight",
            "indexer.attn_q_b.weight",
            s.index_heads * s.index_dim * s.q_lora,
        ),
        ("k_norm.bias", "indexer.k_norm.bias", s.index_dim),
        (
            "wk_gate_ape",
            "indexer_compressor_ape.weight",
            4 * s.index_dim,
        ),
    ] {
        let name = hf(1, &format!("attention.indexer.{rest}"));
        let want: Vec<f32> = (0..n).map(|i| bf16_at(&name, i)).collect();
        let to = format!("blk.1.{to}");
        assert_eq!(decl[&to].0, GgmlType::F32, "{to}");
        assert_eq!(made(&to), want, "{to}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A move reads one shape and type: another is refused by name and the tensor is left as it was.
#[test]
fn a_move_of_another_shape_is_refused_and_moves_nothing() {
    let roped = Step::Rows(Move::HalvesToPairs { head: 6, rope: 4 });
    let bf16 = GgmlType::BF16;
    for (step, ty, dims, bytes) in [
        (&roped, bf16, vec![2, 11], 44),
        (&roped, GgmlType::F32, vec![2, 6], 48),
        (&roped, bf16, vec![12], 24),
        (&Step::TransposeHeads, bf16, vec![2, 6], 24),
        (&Step::TransposeHeads, GgmlType::F32, vec![2, 3, 2], 48),
        (&Step::Exp, bf16, vec![6], 12),
        (&Step::Exp, GgmlType::F32, vec![3, 2], 24),
        (&Step::Dims(vec![4, 1, 3]), GgmlType::F32, vec![2, 3], 24),
    ] {
        let mut t = Normal {
            type_id: ty.as_u32(),
            bytes: (0..bytes).collect(),
            dims,
            scale: vec![],
        };
        let before = (t.dims.clone(), t.bytes.clone());
        let e = step.apply("the_tensor", &mut t).unwrap_err();
        assert!(e.contains("the_tensor") && e.contains("reads"), "{e}");
        assert_eq!((t.dims, t.bytes), before);
    }
    let mut t = Normal {
        type_id: GgmlType::F32.as_u32(),
        dims: vec![1],
        bytes: 1000f32.to_le_bytes().to_vec(),
        scale: vec![],
    };
    let e = Step::Exp.apply("A_log", &mut t).unwrap_err();
    assert!(e.contains("A_log") && e.contains("at 0"), "{e}");
}

/// A folder that is not the config's is refused by the tensor: one missing, one of another shape, a
/// tensor of the other kind of layer, and a stem no layer has.
#[test]
fn a_folder_of_another_shape_is_refused_by_tensor() {
    let config = config(&TOY);
    let base = stored(&config);
    let layer = |b: usize, rest: &str| format!("model.layers.{b}.{rest}");
    let without = |name: &str| -> Entries {
        let kept: Entries = base.iter().filter(|t| t.0 != name).cloned().collect();
        assert_eq!(kept.len() + 1, base.len(), "{name}");
        kept
    };
    for name in [
        layer(0, "attention.A_log"),
        layer(1, "attention.indexer.wk_gate_ape"),
        layer(1, "attention.w_vc"),
        layer(2, "mlp.gate.expert_bias"),
    ] {
        let e = refusal(&config, &without(&name));
        assert!(e.contains(&name) && e.contains("missing"), "{e}");
    }
    let name = layer(2, "mlp.gate.weight");
    let mut other = without(&name);
    other.push((name.clone(), Dtype::Bf16, vec![TOY.experts, TOY.hidden / 2]));
    let e = refusal(&config, &other);
    assert!(e.contains(&name) && e.contains("[4, 128]"), "{e}");
    for name in [
        layer(0, "attention.w_kc"),
        layer(0, "attention.f_a_proj.weight"),
        layer(1, "attention.b_proj.weight"),
        layer(4, "input_layernorm.weight"),
        "model.norm.bias".to_string(),
    ] {
        let mut more = base.clone();
        more.push((name.clone(), Dtype::Bf16, vec![32, 64]));
        let e = refusal(&config, &more);
        assert!(
            e.contains(&name) && e.contains("no layer of this config"),
            "{e}"
        );
    }
}

/// Every switch the described layers hold to one value, at another value, and a key the map does not
/// know: refused by its key. So is a switch left out where the publisher's class has another default.
#[test]
fn a_config_of_another_switch_is_refused_by_key() {
    let edit = |key: &str, value: Option<Json>| {
        let mut c = config(&TOY);
        let text = c["text_config"].as_object_mut().unwrap();
        match value {
            Some(v) => text.insert(key.into(), v),
            None => text.remove(key),
        };
        Checkpoint::parse(&c)
            .expect_err(&format!("{key} is refused"))
            .to_string()
    };
    for (key, value, want) in [
        ("no_kda_lora", json!(false), "no_kda_lora"),
        ("use_kda_lora", json!(true), "use_kda_lora"),
        ("kda_safe_gate", json!(false), "kda_safe_gate"),
        ("kda_lower_bound", json!(0.5), "not below 0"),
        ("linear_silu", json!(false), "linear_silu"),
        ("group_norm_size", json!(2), "group_norm_size"),
        ("use_mla_nope", json!(true), "use_mla_nope"),
        (
            "gated_attention_proj_granularity_type",
            json!("element_wise"),
            "gated_attention_proj_granularity_type",
        ),
        (
            "index_weighted_pooling",
            json!(false),
            "index_weighted_pooling",
        ),
        (
            "index_kpool_always_select_tail",
            json!(false),
            "index_kpool_always_select_tail",
        ),
        ("index_k_norm_type", json!("RMSNorm"), "index_k_norm_type"),
        (
            "indexer_rope_interleave",
            json!(false),
            "indexer_rope_interleave",
        ),
        ("index_compress_ratio", json!(1), "whole pools of two"),
        ("index_topk", json!(10), "index_topk 10"),
        ("index_head_dim", json!(8), "no wider than the 8"),
        ("rope_interleave", json!(false), "rope_interleave"),
        ("rope_scaling", json!({"type": "yarn"}), "rope_scaling"),
        ("rotary_dim", json!(16), "qk_rope_head_dim 8"),
        ("mrope_section", json!([1, 1, 1]), "not three axes"),
        ("qk_head_dim", json!(19), "qk_nope_head_dim 10"),
        ("num_key_value_heads", json!(1), "num_attention_heads 2"),
        ("layer_group_size", json!(8), "layer_group_size"),
        ("layer_group_size", json!([1, 0, 1]), "holds 3 entries"),
        ("layer_group_size", json!([1, 0, 2, 0]), "entry 2 is 2"),
        ("layer_group_size", json!([1, 1, 1, 1]), "one kind of layer"),
        ("n_group", json!(3), "in equal groups"),
        ("topk_group", json!(3), "topk_group 3"),
        ("num_experts_per_tok", json!(3), "exceeds the experts"),
        ("norm_topk_prob", json!(false), "norm_topk_prob"),
        ("scoring_func", json!("softmax"), "scoring_func"),
        ("score_function", json!("softmax"), "score_function"),
        ("topk_method", json!("greedy"), "topk_method"),
        (
            "moe_router_enable_expert_bias",
            json!(false),
            "moe_router_enable_expert_bias",
        ),
        ("num_shared_experts", json!(2), "num_shared_experts"),
        ("first_k_dense_replace", json!(4), "leaves no routed layer"),
        (
            "expert_swiglu_limit_list",
            json!([0, 0, -1, 0]),
            "entry 2 is -1",
        ),
        (
            "share_expert_swiglu_limit_list",
            json!([0]),
            "holds 1 entries",
        ),
        ("hidden_act", json!("gelu"), "hidden_act"),
        ("use_latent_moe", json!(true), "use_latent_moe"),
        (
            "use_attention_residual",
            json!(true),
            "use_attention_residual",
        ),
        (
            "use_power_adaptive_activation",
            json!(true),
            "use_power_adaptive_activation",
        ),
        (
            "num_nextn_predict_layers",
            json!(1),
            "num_nextn_predict_layers",
        ),
        ("use_nGPT", json!(true), "use_nGPT"),
        ("use_qkv_bias", json!(true), "use_qkv_bias"),
        ("a_new_key", json!(1), "a_new_key"),
    ] {
        let e = edit(key, Some(value));
        assert!(e.contains(key) && e.contains(want), "{key}: {e}");
    }
    for key in [
        "layer_group_size",
        "no_kda_lora",
        "kda_safe_gate",
        "kda_lower_bound",
        "index_weighted_pooling",
        "index_compress_ratio",
        "gated_attention_proj_granularity_type",
        "expert_swiglu_limit_list",
        "share_expert_swiglu_limit_list",
        "rope_interleave",
        "norm_topk_prob",
    ] {
        let e = edit(key, None);
        assert!(e.contains(key), "{key}: {e}");
    }
    let mut c = config(&TOY);
    c["norm_query_embeds"] = json!(true);
    let e = Checkpoint::parse(&c).unwrap_err().to_string();
    assert!(e.contains("norm_query_embeds"), "{e}");
}
