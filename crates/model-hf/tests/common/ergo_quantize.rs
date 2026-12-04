//! Shared by the Ergo quantize gate (`ergo_quantize.rs`): a toy Amazon Ergo checkpoint folder on disk
//! with bytes in every stored format the released one has, the tensors' table the ggml-org GGUF
//! holds of a folder of a config, and the MXFP4 block's bytes and OCP value written from the
//! format's definition.

use std::collections::BTreeMap;
use std::path::Path;

use gguf::quant::GgmlType;
use safetensors::{Dtype, Folder};
use serde_json::{Value as Json, json};

/// The released `config.json`, as the folder holds it (the toy and the cut differ in their layer count
/// and widths).
pub const REAL_CONFIG: &str = r#"{"architectures":["ErgoForCausalLM"],"bos_token_id":2,"eos_token_id":1,"first_dense_intermediate_size":32768,"global_attention_every_n_layers":4,"global_attention_scale":null,"head_dim":128,"hidden_size":8192,"intermediate_size":4096,"local_attention_window":512,"max_position_embeddings":1048576,"model_flavor":"55b","model_type":"ergo","moe_expert_output_rms_norm":true,"moe_intermediate_size":4096,"moe_latent_size":0,"moe_load_balance_strategy":"deepseek","moe_routed_scaling_factor":2.8284271247461903,"moe_routing_method":"sigmoid_topk","num_attention_heads":64,"num_dense_blocks":1,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":64,"num_key_value_heads":8,"pad_token_id":0,"quantization_config":{"quant_method":"mxfp4"},"rms_norm_eps":1e-12,"rope_theta":1000000.0,"shared_intermediate_size":8192,"source_tp_size":1,"tie_word_embeddings":false,"torch_dtype":"bfloat16","vocab_size":262144}"#;

// The toy's widths: every first dim of a routed plane a whole 32-value block along its rows and
// its columns.
pub const LAYERS: usize = 4;
pub const DENSE_LAYERS: usize = 1;
pub const E: usize = 128;
pub const HEADS: usize = 4;
pub const KV: usize = 2;
pub const D: usize = 32;
pub const QKV: usize = (HEADS + 2 * KV) * D;
pub const EXPERTS: usize = 8;
pub const FF: usize = 64;
pub const SHARED: usize = 96;
pub const DENSE_FF: usize = 160;
/// The toy vocabulary: its eighteen text pieces and the byte fallback's 256.
pub const VOCAB: usize = TEXT_PIECES.len() + 256;
pub const WINDOW: usize = 16;

/// The toy's text pieces in id order: text, SentencePiece's type (NORMAL 1, UNKNOWN 2, CONTROL 3,
/// USER_DEFINED 4) and score. The released model's first pieces in its order (pad, eos, bos, unk,
/// a normal, a control), its byte pieces aside, a user-defined piece (`<tool>`) and its two the
/// reference names as an end (`<end_of_turn>`, `</s>`). All three are plain added tokens of
/// `tokenizer.json`: HF splits a text on them, so the header types them USER_DEFINED and serving
/// does too (the last two control beside it and an end of generation, where the loader's names
/// promote them).
const TEXT_PIECES: [(&str, i64, f32); 18] = [
    ("<pad>", 3, 0.0),
    ("<eos>", 3, 0.0),
    ("<bos>", 3, 0.0),
    ("<unk>", 2, 0.0),
    ("<mask>", 1, -3.0),
    ("<ctrl100>", 3, 0.0),
    ("▁", 1, -2.0),
    ("▁hello", 1, -6.0),
    ("world", 1, -7.5),
    ("▁wor", 1, -9.0),
    ("ld", 1, -10.25),
    ("▔", 1, -12.0),
    ("er", 1, -13.5),
    ("<eod>", 3, 0.0),
    ("▁한", 1, -15.0),
    ("<tool>", 4, -20.0),
    ("<end_of_turn>", 4, -21.0),
    ("</s>", 4, -22.0),
];

/// The toy `tokenizer.model`'s pieces in id order: the text pieces, then the byte fallback's 256
/// (`<0x00>` to `<0xFF>`, each SentencePiece's BYTE 6, as serving's tokenizer requires of a
/// SentencePiece vocabulary).
pub fn pieces() -> Vec<(String, i64, f32)> {
    TEXT_PIECES
        .iter()
        .map(|(text, ty, score)| ((*text).to_string(), *ty, *score))
        .chain((0..256u16).map(|b| (format!("<0x{b:02X}>"), 6, -100.0 - f32::from(b))))
        .collect()
}

/// The toy's `chat_template.jinja`.
pub const CHAT_TEMPLATE: &str =
    "{%- for m in messages %}{{ m['role'] }}<ctrl0>{{ m['content'] }}<ctrl100>\n{%- endfor %}";

/// The real config at the toy's widths.
pub fn toy_config() -> Json {
    let mut c: Json = serde_json::from_str(REAL_CONFIG).expect("the config parses");
    for (key, v) in [
        ("hidden_size", json!(E)),
        ("intermediate_size", json!(FF)),
        ("num_hidden_layers", json!(LAYERS)),
        ("num_dense_blocks", json!(DENSE_LAYERS)),
        ("num_attention_heads", json!(HEADS)),
        ("num_key_value_heads", json!(KV)),
        ("head_dim", json!(D)),
        ("local_attention_window", json!(WINDOW)),
        ("max_position_embeddings", json!(256)),
        ("first_dense_intermediate_size", json!(DENSE_FF)),
        ("moe_intermediate_size", json!(FF)),
        ("shared_intermediate_size", json!(SHARED)),
        ("num_experts", json!(EXPERTS)),
        ("num_experts_per_tok", json!(2)),
        ("vocab_size", json!(VOCAB)),
    ] {
        c[key] = v;
    }
    c
}

/// A byte of the toy's stored data: a hash of the tensor's name and the byte's place in it, so
/// every tensor differs and a tensor is the same wherever it is read.
fn byte(name: &str, i: usize) -> u8 {
    let h = name.bytes().fold(0x811c_9dc5u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    });
    (h.wrapping_add((i as u32).wrapping_mul(0x9e37_79b9)) >> 13) as u8
}

/// A finite f32 of the toy's in `[-span, span)`.
fn unit(name: &str, i: usize, span: f32) -> f32 {
    (u32::from(byte(name, 2 * i)) | u32::from(byte(name, 2 * i + 1)) << 8) as f32 / 65_536.0
        * (2.0 * span)
        - span
}

/// One stored tensor: name, dtype, shape and bytes.
pub type Stored = (String, Dtype, Vec<usize>, Vec<u8>);

/// The toy folder's tensors, as the released checkpoint names, types and shapes them: BF16 matrices,
/// F32 vectors and the F32 token embedding, and each routed projection as one U8 plane of E2M1 pairs
/// beside its U8 plane of E8M0 scales.
pub fn toy_tensors() -> Vec<Stored> {
    let mut t: Vec<Stored> = Vec::new();
    let f32s = |t: &mut Vec<Stored>, name: &str, shape: &[usize], span: f32| {
        let n = shape.iter().product::<usize>();
        t.push((
            name.to_string(),
            Dtype::F32,
            shape.to_vec(),
            (0..n)
                .flat_map(|i| unit(name, i, span).to_le_bytes())
                .collect(),
        ));
    };
    let bf16 = |t: &mut Vec<Stored>, name: &str, shape: &[usize]| {
        let n = shape.iter().product::<usize>();
        t.push((
            name.to_string(),
            Dtype::Bf16,
            shape.to_vec(),
            (0..n)
                .map(|i| ((unit(name, i, 2.0).to_bits() >> 16) as u16).to_le_bytes())
                .collect::<Vec<[u8; 2]>>()
                .into_iter()
                .flatten()
                .collect(),
        ));
    };
    // A routed projection of `rows` by `k` a stack: E2M1 pairs `[experts, rows, k/2]`, and an E8M0
    // scale 32 values `[experts, rows, k/32]`, none the format's NaN (0xFF).
    let mx = |t: &mut Vec<Stored>, name: &str, rows: usize, k: usize| {
        t.push((
            name.to_string(),
            Dtype::U8,
            vec![EXPERTS, rows, k / 2],
            (0..EXPERTS * rows * k / 2).map(|i| byte(name, i)).collect(),
        ));
        // The scale bytes differ expert to expert, row to row and block to block (a period that
        // divides an expert's scales would make a plane copied from the wrong expert invisible).
        let scale = format!("{name}_scale");
        t.push((
            scale.clone(),
            Dtype::U8,
            vec![EXPERTS, rows, k / 32],
            (0..EXPERTS * rows * k / 32)
                .map(|i| 100 + byte(&scale, i) % 40)
                .collect(),
        ));
    };
    f32s(&mut t, "tok_embeddings.weight", &[VOCAB, E], 2.0);
    bf16(&mut t, "output.weight", &[VOCAB, E]);
    f32s(&mut t, "norm.weight", &[E], 1.0);
    for l in 0..LAYERS {
        let p = format!("layers.{l}.");
        let n = |rest: &str| format!("{p}{rest}");
        for rest in ["attention.k_norm.weight", "attention.q_norm.weight"] {
            f32s(&mut t, &n(rest), &[D], 1.0);
        }
        bf16(&mut t, &n("attention.wo.weight"), &[E, HEADS * D]);
        bf16(&mut t, &n("attention.wqkv.weight"), &[QKV, E]);
        f32s(&mut t, &n("attention_norm.weight"), &[E], 1.0);
        if l < DENSE_LAYERS {
            bf16(&mut t, &n("feed_forward.down.weight"), &[E, DENSE_FF]);
            bf16(&mut t, &n("feed_forward.up.weight"), &[DENSE_FF, E]);
        } else {
            mx(&mut t, &n("feed_forward.down_proj"), E, FF);
            mx(&mut t, &n("feed_forward.up_proj"), FF, E);
            f32s(
                &mut t,
                &n("feed_forward.expert_output_norm.scale"),
                &[EXPERTS, E],
                1.0,
            );
            bf16(&mut t, &n("feed_forward.gate_kernel"), &[E, EXPERTS]);
            f32s(&mut t, &n("feed_forward.router_bias"), &[EXPERTS], 1.0);
            bf16(&mut t, &n("feed_forward.shared_down_proj"), &[SHARED, E]);
            bf16(&mut t, &n("feed_forward.shared_up_proj"), &[E, SHARED]);
            f32s(
                &mut t,
                &n("feed_forward.shared_expert_output_norm.scale"),
                &[E],
                1.0,
            );
        }
        f32s(&mut t, &n("ffn_norm.weight"), &[E], 1.0);
        f32s(&mut t, &n("post_attention_norm.weight"), &[E], 1.0);
        // The residual gates: `[-2, 2)`.
        f32s(&mut t, &n("post_attention_residual.scale"), &[E], 2.0);
        f32s(&mut t, &n("post_ffn_norm.weight"), &[E], 1.0);
        f32s(&mut t, &n("post_ffn_residual.scale"), &[E], 2.0);
    }
    t
}

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A length-delimited protobuf field.
fn delim(number: u32, bytes: &[u8], out: &mut Vec<u8>) {
    varint(u64::from(number) << 3 | 2, out);
    varint(bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

/// The toy `tokenizer.model`: SentencePiece's `ModelProto`, the pieces in id order, a trainer spec
/// and a normalizer spec that adds no dummy prefix.
pub fn toy_spm_model() -> Vec<u8> {
    let mut m = Vec::new();
    for (text, ty, score) in pieces() {
        let mut p = Vec::new();
        delim(1, text.as_bytes(), &mut p);
        varint(2 << 3 | 5, &mut p);
        p.extend_from_slice(&score.to_le_bytes());
        varint(3 << 3, &mut p);
        varint(ty as u64, &mut p);
        delim(1, &p, &mut m);
    }
    delim(2, &[0x08, 0x10], &mut m);
    let mut normalizer = Vec::new();
    varint(3 << 3, &mut normalizer);
    varint(0, &mut normalizer);
    delim(3, &normalizer, &mut m);
    m
}

/// The toy `tokenizer.json`: the hub's shape (a BPE model of byte fallback over the pieces, the
/// control and unknown pieces added as special, the user-defined one added as not special).
fn toy_tokenizer_json() -> Json {
    let vocab: serde_json::Map<String, Json> = pieces()
        .iter()
        .enumerate()
        .map(|(id, (text, _, _))| (text.clone(), json!(id)))
        .collect();
    let added: Vec<Json> = pieces()
        .iter()
        .enumerate()
        .filter(|(_, (_, ty, _))| matches!(ty, 2..=4))
        .map(|(id, (text, ty, _))| {
            json!({"id":id,"content":text,"single_word":false,"lstrip":false,"rstrip":false,
                "normalized":false,"special":matches!(ty, 2 | 3)})
        })
        .collect();
    json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":added,
        "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
        "model":{"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,
            "end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"ignore_merges":false,
            "vocab":vocab,"merges":["▁ he","he llo"]}})
}

/// The tensors in the two shards and the index, as [`write_toy_folder`] lays them out: the
/// unlayered ones and the first two layers, then the last two.
fn write_folder(dir: &Path, tensors: Vec<Stored>) {
    std::fs::create_dir_all(dir).unwrap();
    let split = tensors
        .iter()
        .position(|t| t.0.starts_with("layers.2."))
        .expect("layers 2 and 3 are the second shard's");
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    for (file, part) in [
        ("model-00001-of-00002.safetensors", &tensors[..split]),
        ("model-00002-of-00002.safetensors", &tensors[split..]),
    ] {
        let views: Vec<(&str, &str, &[usize], &[u8])> = part
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), d.name(), s.as_slice(), b.as_slice()))
            .collect();
        std::fs::write(dir.join(file), safetensors::write(&views)).unwrap();
        for (n, _, _, _) in part {
            weight_map.insert(n.clone(), file.to_string());
        }
    }
    std::fs::write(
        dir.join(Folder::INDEX),
        json!({ "metadata": {}, "weight_map": weight_map }).to_string(),
    )
    .unwrap();
}

/// The toy folder at `dir`.
pub fn write_toy_folder(dir: &Path) {
    write_variant(dir, &[], &[], toy_config());
}

/// A toy folder at `dir`: its own tensors less the ones `without` names, the tensors `extra`
/// beside them, and `config` as its `config.json`; the tokenizer's files the toy's.
pub fn write_variant(dir: &Path, extra: &[Stored], without: &[&str], config: Json) {
    let mut tensors: Vec<Stored> = toy_tensors()
        .into_iter()
        .filter(|t| !without.contains(&t.0.as_str()))
        .collect();
    tensors.extend_from_slice(extra);
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    write_folder(dir, tensors);
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer.model"), toy_spm_model()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), toy_tokenizer_json().to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"ErgoTokenizer","model_max_length":1048576,"bos_token":"<bos>","eos_token":"<ctrl100>","unk_token":"<unk>","pad_token":"<pad>","add_bos_token":false,"add_eos_token":false,"clean_up_tokenization_spaces":false,"response_template":{"start_anchor":"Assistant<ctrl0>"},"sanitize_control_tokens":true}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"bos_token_id":2,"do_sample":true,"eos_token_id":[1,5],"max_new_tokens":131072,"pad_token_id":0,"temperature":1.0,"top_p":0.99}"#,
    )
    .unwrap();
    std::fs::write(dir.join("chat_template.jinja"), CHAT_TEMPLATE).unwrap();
}

// ---------------------------------------------------------------------------------------------
// What the ggml-org file holds of a folder

/// The GGUF the ggml-org conversion writes of a folder of `config` (the toy's or the cut's), tensor
/// by tensor: name, dims and type under the file type Q8_0 and the rule keeping the stacks MXFP4 —
/// every matrix of the checkpoint's BF16 or F32 Q8_0, the routed stacks MXFP4, every vector, the
/// router and the expert norm F32 — worked out from the config by hand, stem by stem as
/// `ggml-org/Ergo-GGUF`'s table lists them.
pub fn expected_tensors(config: &Json) -> BTreeMap<String, (Vec<u64>, GgmlType)> {
    let n = |key: &str| config[key].as_u64().expect(key);
    let (layers, dense, hidden, experts) = (
        n("num_hidden_layers"),
        n("num_dense_blocks"),
        n("hidden_size"),
        n("num_experts"),
    );
    let (heads, kv, head) = (
        n("num_attention_heads"),
        n("num_key_value_heads"),
        n("head_dim"),
    );
    let (ff, shared, dense_ff, vocab) = (
        n("moe_intermediate_size"),
        n("shared_intermediate_size"),
        n("first_dense_intermediate_size"),
        n("vocab_size"),
    );
    let mut t: BTreeMap<String, (Vec<u64>, GgmlType)> = [
        (
            "token_embd.weight".to_string(),
            (vec![hidden, vocab], GgmlType::Q8_0),
        ),
        (
            "output.weight".to_string(),
            (vec![hidden, vocab], GgmlType::Q8_0),
        ),
        (
            "output_norm.weight".to_string(),
            (vec![hidden], GgmlType::F32),
        ),
    ]
    .into();
    for l in 0..layers {
        let mut put = |stem: &str, dims: Vec<u64>, ty: GgmlType| {
            t.insert(format!("blk.{l}.{stem}"), (dims, ty));
        };
        for stem in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "attn_resid_scale.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
            "ffn_resid_scale.weight",
        ] {
            put(stem, vec![hidden], GgmlType::F32);
        }
        put("attn_q_norm.weight", vec![head], GgmlType::F32);
        put("attn_k_norm.weight", vec![head], GgmlType::F32);
        put(
            "attn_qkv.weight",
            vec![hidden, (heads + 2 * kv) * head],
            GgmlType::Q8_0,
        );
        put(
            "attn_output.weight",
            vec![hidden, heads * head],
            GgmlType::Q8_0,
        );
        if l < dense {
            put("ffn_up.weight", vec![hidden, dense_ff], GgmlType::Q8_0);
            put("ffn_down.weight", vec![dense_ff, hidden], GgmlType::Q8_0);
        } else {
            put("ffn_gate_inp.weight", vec![hidden, experts], GgmlType::F32);
            put("exp_probs_b.bias", vec![experts], GgmlType::F32);
            put(
                "ffn_up_exps.weight",
                vec![hidden, ff, experts],
                GgmlType::MXFP4,
            );
            put(
                "ffn_down_exps.weight",
                vec![ff, hidden, experts],
                GgmlType::MXFP4,
            );
            put(
                "ffn_post_exp_norm.weight",
                vec![hidden, experts],
                GgmlType::F32,
            );
            put("ffn_up_shexp.weight", vec![hidden, shared], GgmlType::Q8_0);
            put(
                "ffn_down_shexp.weight",
                vec![shared, hidden],
                GgmlType::Q8_0,
            );
            put("ffn_post_shexp_norm.weight", vec![hidden], GgmlType::F32);
        }
    }
    t
}

/// The `ergo.*` keys the conversion writes of `config`, with the ggml-org file's types, and the
/// sliding-window pattern of its layer count.
pub fn expected_arch_keys(config: &Json) -> Vec<(String, gguf::Value)> {
    use gguf::Value;
    let u = |key: &str| Value::U32(u32::try_from(config[key].as_u64().expect(key)).unwrap());
    let f = |key: &str| {
        Value::F32(
            config[key]
                .as_f64()
                .expect(key)
                .clamp(f32::MIN as f64, f32::MAX as f64) as f32,
        )
    };
    let layers = config["num_hidden_layers"].as_u64().expect("layers");
    let every = config["global_attention_every_n_layers"]
        .as_u64()
        .expect("every");
    let key = |suffix: &str, v: Value| (format!("ergo.{suffix}"), v);
    vec![
        key("block_count", u("num_hidden_layers")),
        key("context_length", u("max_position_embeddings")),
        key("embedding_length", u("hidden_size")),
        key("feed_forward_length", u("first_dense_intermediate_size")),
        key("attention.head_count", u("num_attention_heads")),
        key("attention.head_count_kv", u("num_key_value_heads")),
        key("rope.freq_base", f("rope_theta")),
        key("attention.layer_norm_rms_epsilon", f("rms_norm_eps")),
        key("expert_count", u("num_experts")),
        key("expert_used_count", u("num_experts_per_tok")),
        key("attention.key_length", u("head_dim")),
        key("attention.value_length", u("head_dim")),
        key("leading_dense_block_count", u("num_dense_blocks")),
        key("expert_feed_forward_length", u("moe_intermediate_size")),
        key(
            "expert_shared_feed_forward_length",
            u("shared_intermediate_size"),
        ),
        key("expert_shared_count", Value::U32(1)),
        key("expert_gating_func", Value::U32(2)),
        key("expert_weights_norm", Value::Bool(true)),
        key("expert_weights_scale", f("moe_routed_scaling_factor")),
        key("attention.sliding_window", u("local_attention_window")),
        key(
            "attention.sliding_window_pattern",
            Value::Array(
                (0..layers)
                    .map(|l| Value::Bool((l + 1) % every != 0))
                    .collect(),
            ),
        ),
    ]
}

/// The `tokenizer.*` keys the conversion writes of the toy's files.
pub fn expected_toy_tokenizer_keys() -> Vec<(String, gguf::Value)> {
    use gguf::Value;
    let key = |suffix: &str, v: Value| (format!("tokenizer.{suffix}"), v);
    vec![
        key("ggml.model", Value::String("llama".into())),
        key("ggml.pre", Value::String("default".into())),
        key(
            "ggml.tokens",
            Value::Array(
                pieces()
                    .iter()
                    .map(|(text, _, _)| Value::String(text.clone()))
                    .collect(),
            ),
        ),
        key(
            "ggml.scores",
            Value::Array(
                pieces()
                    .iter()
                    .map(|(_, _, score)| Value::F32(*score))
                    .collect(),
            ),
        ),
        key(
            "ggml.token_type",
            Value::Array(
                pieces()
                    .iter()
                    .map(|(_, ty, _)| {
                        // UNKNOWN, CONTROL, UNUSED and BYTE as the model types them; the toy's
                        // USER_DEFINED pieces are each a plain added token of `tokenizer.json`,
                        // which the header types USER_DEFINED so that serving splits on it as HF
                        // does; the rest NORMAL.
                        Value::I32(i32::try_from(*ty).unwrap())
                    })
                    .collect(),
            ),
        ),
        key("ggml.bos_token_id", Value::U32(2)),
        key("ggml.eos_token_id", Value::U32(5)),
        key("ggml.unknown_token_id", Value::U32(3)),
        key("ggml.padding_token_id", Value::U32(0)),
        key("ggml.add_bos_token", Value::Bool(false)),
        key("ggml.add_eos_token", Value::Bool(false)),
        key("chat_template", Value::String(CHAT_TEMPLATE.into())),
        key("ggml.clean_spaces", Value::Bool(false)),
        key("ggml.add_space_prefix", Value::Bool(false)),
    ]
}

// ---------------------------------------------------------------------------------------------
// MXFP4, from the format's definition

/// E2M1's values: code `c` is `c & 7` on the ladder 0, 0.5, 1, 1.5, 2, 3, 4, 6, negated when bit 3
/// is set.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// One routed projection as the checkpoint stores it: every expert a plane of `rows` by `k`
/// values, the E2M1 pairs (`[experts, rows, k/2]`, value `2i` the low nibble of byte `i`, `2i + 1`
/// its high nibble) and the E8M0 scales (`[experts, rows, k/32]`, a scale 32 values), expert after
/// expert.
pub struct Plane<'a> {
    pub rows: usize,
    pub k: usize,
    pub codes: &'a [u8],
    pub scales: &'a [u8],
}

impl Plane<'_> {
    fn row(&self, e: usize, r: usize) -> usize {
        e * self.rows + r
    }

    fn codes_of(&self, row: usize) -> &[u8] {
        &self.codes[row * self.k / 2..][..self.k / 2]
    }

    fn scales_of(&self, row: usize) -> &[u8] {
        &self.scales[row * self.k / 32..][..self.k / 32]
    }

    /// Expert `e`'s MXFP4 blocks as the GGUF holds them, `rows * (k/32)` of 17 bytes: a block is
    /// its E8M0 scale byte, then 16 code bytes of which byte `j` holds the block's value `j` in
    /// its low nibble and its value `j + 16` in its high one — the checkpoint's own scale and 32
    /// codes of that block, only the nibbles moved (the converter's `repack_mxfp4_blocks`).
    pub fn blocks(&self, e: usize) -> Vec<u8> {
        let blocks = self.k / 32;
        let mut out = Vec::with_capacity(self.rows * blocks * 17);
        for r in 0..self.rows {
            let row = self.row(e, r);
            let (codes, scales) = (self.codes_of(row), self.scales_of(row));
            for b in 0..blocks {
                out.push(scales[b]);
                let codes = &codes[b * 16..][..16];
                let value = |n: usize| (codes[n / 2] >> (4 * (n % 2))) & 0x0f;
                for j in 0..16 {
                    out.push(value(j) | value(j + 16) << 4);
                }
            }
        }
        out
    }

    /// The OCP MXFP4 decode of expert `e`: `rows` rows of `k` values, each its E2M1 code's value
    /// times `2^(E8M0 - 127)` of its block's scale.
    pub fn values(&self, e: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.k);
        for r in 0..self.rows {
            let row = self.row(e, r);
            let (codes, scales) = (self.codes_of(row), self.scales_of(row));
            for (b, &exponent) in scales.iter().enumerate() {
                let scale = 2.0f32.powi(i32::from(exponent) - 127);
                for j in 0..32 {
                    let i = b * 32 + j;
                    let code = (codes[i / 2] >> (4 * (i % 2))) & 0x0f;
                    let magnitude = E2M1[usize::from(code & 7)];
                    out.push(if code & 8 == 0 { magnitude } else { -magnitude } * scale);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Comparisons that name the first difference: never the vectors, which a whole expert stack makes a
// gigabyte of.

/// `a` and `b` the same bytes, else a panic naming the first offset they differ at and the two
/// bytes there.
pub fn assert_same_bytes(a: &[u8], b: &[u8], what: impl std::fmt::Display) {
    if a.len() != b.len() {
        panic!("{what}: {} bytes against {}", a.len(), b.len());
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        None => {}
        Some(at) => panic!(
            "{what}: byte {at} of {} is {:#04x}, the other's {:#04x}",
            a.len(),
            a[at],
            b[at]
        ),
    }
}

/// [`assert_same_bytes`] of f32 values, by `==` (a zero's sign is nothing): the first value that
/// differs and the two values, with their bits.
pub fn assert_same_f32s(a: &[f32], b: &[f32], what: impl std::fmt::Display) {
    if a.len() != b.len() {
        panic!("{what}: {} values against {}", a.len(), b.len());
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        None => {}
        Some(at) => panic!(
            "{what}: value {at} of {} is {} ({:#010x}), the other's {} ({:#010x})",
            a.len(),
            a[at],
            a[at].to_bits(),
            b[at],
            b[at].to_bits()
        ),
    }
}

/// `values` as the F32 bytes the file holds them in.
pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
