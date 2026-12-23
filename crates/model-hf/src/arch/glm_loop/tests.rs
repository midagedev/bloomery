use gguf::GgmlType;
use hf::quant_config::Config;
use serde_json::json;

use super::*;
use crate::folder::{self, Keep};
use crate::test_support::{Entries, temp_dir, tokenizer, write_folder};

/// The counts of a model of this shape, as its config spells them.
struct Shape {
    /// The prelude, the loop region and the coda.
    regions: [usize; 3],
    /// The trunk layers with an indexer of their own.
    full: fn(usize) -> bool,
    dense: usize,
    hidden: usize,
    vocab: usize,
    heads: usize,
    q_lora: usize,
    kv_lora: usize,
    nope: usize,
    rope: usize,
    sections: [usize; 3],
    v_head: usize,
    index_heads: usize,
    index_dim: usize,
    dense_ff: usize,
    expert_ff: usize,
    experts: usize,
}

/// GLM-5.4.
const REAL: Shape = Shape {
    regions: [26, 28, 24],
    full: |l| l < 3 || (l - 2).is_multiple_of(4),
    dense: 3,
    hidden: 6144,
    vocab: 154_880,
    heads: 64,
    q_lora: 2048,
    kv_lora: 512,
    nope: 192,
    rope: 64,
    sections: [8, 12, 12],
    v_head: 256,
    index_heads: 32,
    index_dim: 128,
    dense_ff: 12288,
    expert_ff: 2048,
    experts: 256,
};

/// A model small enough to write: a full and a shared indexer layer in each region, a dense
/// first layer, no two widths alike where a swap of two would go unseen.
const TOY: Shape = Shape {
    regions: [2, 2, 2],
    full: |l| l.is_multiple_of(2),
    dense: 1,
    hidden: 64,
    vocab: 8,
    heads: 2,
    q_lora: 32,
    kv_lora: 32,
    nope: 10,
    rope: 8,
    sections: [1, 1, 2],
    v_head: 16,
    index_heads: 3,
    index_dim: 24,
    dense_ff: 96,
    expert_ff: 32,
    experts: 4,
};

/// The config of a model of `s`, in the checkpoint's own spelling.
fn config(s: &Shape) -> Json {
    let layers: usize = s.regions.iter().sum();
    let list = |f: &dyn Fn(usize) -> &'static str| (0..layers).map(f).collect::<Vec<_>>();
    let mut text = json!({
        "attention_bias": false, "attention_dropout": 0.0, "dtype": "bfloat16",
        "eos_token_id": [2], "first_k_dense_replace": s.dense, "hidden_act": "silu",
        "hidden_size": s.hidden, "index_head_dim": s.index_dim, "index_n_heads": s.index_heads,
        "index_share_for_mtp_iteration": true, "index_topk": 2048,
        "indexer_rope_interleave": true,
        "indexer_types": list(&|l| if (s.full)(l) { "full" } else { "shared" }),
        "intermediate_size": s.dense_ff, "kv_lora_rank": s.kv_lora,
        "layer_types": list(&|_| "indexed_attention"),
        "loop_coda_layers": s.regions[2], "loop_cycles": 2, "loop_layers": s.regions[1],
        "loop_prelude_layers": s.regions[0], "loop_swa_window": 128,
        "max_position_embeddings": 1_048_576,
        "mlp_layer_types": list(&|l| if l < s.dense { "dense" } else { "sparse" }),
        "model_type": "glm_loop_text", "moe_intermediate_size": s.expert_ff,
        "moe_router_dtype": "float32",
    });
    let more = json!({
        "n_group": 1, "n_routed_experts": s.experts, "n_shared_experts": 1,
        "norm_topk_prob": true, "num_attention_heads": s.heads, "num_experts_per_tok": 2,
        "num_hidden_layers": layers, "num_key_value_heads": s.heads,
        "num_nextn_predict_layers": 1, "pad_token_id": 2, "q_lora_rank": s.q_lora,
        "qk_head_dim": s.nope + s.rope, "qk_nope_head_dim": s.nope, "qk_rope_head_dim": s.rope,
        "rms_norm_eps": 1e-5, "rope_interleave": true,
        "rope_parameters": {"mrope_section": s.sections, "partial_rotary_factor": 1.0,
            "rope_theta": 8_000_000, "rope_type": "default"},
        "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "tie_word_embeddings": false,
        "topk_group": 1, "topk_method": "noaux_tc", "v_head_dim": s.v_head,
        "vocab_size": s.vocab,
    });
    let object = text.as_object_mut().unwrap();
    object.extend(more.as_object().unwrap().clone());
    json!({
        "architectures": ["GlmLoopForConditionalGeneration"], "eos_token_id": [2],
        "image_token_id": 5, "model_type": "glm_loop", "text_config": text,
        "tie_word_embeddings": false, "transformers_version": "5.28.0",
        "vision_config": {"depth": 24},
        "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3",
            "modules_to_not_convert": ["lm_head", "visual"], "quant_method": "mxfp8",
            "scale_fmt": "ue8m0", "weight_block_size": [1, 32]},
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

/// The real config's table is the real folder: the tensor count and the bytes of the text model
/// in the headers of `zai-org/GLM-5.4` (its index's 118,980 tensors and 780,221,386,756 bytes,
/// less the vision tower's 347 and 1,311,815,680), each FP8 weight beside its scales. It plans
/// with none left over into the header's tensors, and the shapes a header reader holds the file
/// to are the program's.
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
        (118_980 - 347, 780_221_386_756 - 1_311_815_680)
    );
    let p = plan(&config, &entries).unwrap();
    let dims: BTreeMap<&str, (&[u64], u32)> = p
        .planned
        .iter()
        .map(|t| (t.decl.name.as_str(), (&t.decl.dims[..], t.decl.type_id)))
        .collect();
    let (f32, bf16) = (GgmlType::F32.as_u32(), GgmlType::BF16.as_u32());
    for (name, want, ty) in [
        ("token_embd.weight", &[6144, 154_880][..], bf16),
        ("output.weight", &[6144, 154_880], bf16),
        ("output_norm.weight", &[6144], f32),
        ("loop_gate.0.weight", &[6144, 1], f32),
        ("loop_gate.1.bias", &[1], f32),
        ("blk.0.attn_q_a.weight", &[6144, 2048], bf16),
        ("blk.0.attn_q_b.weight", &[2048, 16384], bf16),
        ("blk.0.attn_kv_a_mqa.weight", &[6144, 576], bf16),
        ("blk.3.attn_k_b.weight", &[192, 512, 64], bf16),
        ("blk.3.attn_v_b.weight", &[512, 256, 64], bf16),
        ("blk.3.attn_output.weight", &[16384, 6144], bf16),
        ("blk.6.indexer.attn_q_b.weight", &[2048, 4096], bf16),
        ("blk.6.indexer.attn_k.weight", &[6144, 128], bf16),
        ("blk.6.indexer.k_norm.weight", &[128], f32),
        ("blk.6.indexer.k_norm.bias", &[128], f32),
        ("blk.6.indexer.proj.weight", &[6144, 32], bf16),
        ("blk.2.ffn_down.weight", &[12288, 6144], bf16),
        ("blk.3.ffn_gate_inp.weight", &[6144, 256], f32),
        ("blk.3.exp_probs_b.bias", &[256], f32),
        ("blk.3.ffn_gate_exps.weight", &[6144, 2048, 256], bf16),
        ("blk.77.ffn_down_exps.weight", &[2048, 6144, 256], bf16),
        ("blk.3.ffn_up_shexp.weight", &[6144, 2048], bf16),
        ("blk.78.nextn.eh_proj.weight", &[12288, 6144], bf16),
        ("blk.78.nextn.shared_head_norm.weight", &[6144], f32),
        ("blk.78.indexer.attn_k.weight", &[6144, 128], bf16),
    ] {
        assert_eq!(dims.get(name), Some(&(want, ty)), "{name}");
    }
    // A layer's ten, beside a routed one's eight or a dense one's three; the 22 indexers' five; the
    // model level's seven; the next-token layer's own four.
    assert_eq!(dims.len(), 79 * 10 + 76 * 8 + 3 * 3 + 22 * 5 + 7 + 4);
    let indexers = dims.keys().filter(|n| n.ends_with("indexer.proj.weight"));
    assert_eq!(indexers.count(), 22);
}

/// The header's keys of the real config, each by its name, type and value.
#[test]
fn the_real_config_makes_the_header_s_keys() {
    let map = Checkpoint::parse(&config(&REAL)).unwrap();
    let keys: BTreeMap<String, Value> = trunk::header(ARCH, &map.keys).into_iter().collect();
    let u = Value::U32;
    let types = (0..79)
        .map(|l| Value::Bool(l == 78 || (REAL.full)(l)))
        .collect::<Vec<_>>();
    assert_eq!(
        types.iter().filter(|t| **t == Value::Bool(true)).count(),
        22
    );
    let want: BTreeMap<String, Value> = [
        ("vocab_size", u(154_880)),
        ("context_length", u(1_048_576)),
        ("embedding_length", u(6144)),
        ("block_count", u(79)),
        ("nextn_predict_layers", u(1)),
        ("feed_forward_length", u(12288)),
        ("leading_dense_block_count", u(3)),
        ("attention.head_count", u(64)),
        ("attention.head_count_kv", u(1)),
        ("attention.key_length", u(576)),
        ("attention.value_length", u(512)),
        ("attention.key_length_mla", u(256)),
        ("attention.value_length_mla", u(256)),
        ("attention.q_lora_rank", u(2048)),
        ("attention.kv_lora_rank", u(512)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("attention.sliding_window", u(128)),
        ("attention.indexer.head_count", u(32)),
        ("attention.indexer.key_length", u(128)),
        ("attention.indexer.top_k", u(2048)),
        ("attention.indexer.types", Value::Array(types)),
        ("attention.indexer.rope_last", Value::Bool(true)),
        ("rope.dimension_count", u(64)),
        (
            "rope.dimension_sections",
            Value::Array([8, 12, 12, 0].map(Value::I32).to_vec()),
        ),
        ("rope.freq_base", Value::F32(8e6)),
        ("loop.start", u(26)),
        ("loop.end", u(54)),
        ("loop.count", u(2)),
        ("expert_count", u(256)),
        ("expert_used_count", u(2)),
        ("expert_shared_count", u(1)),
        ("expert_feed_forward_length", u(2048)),
        ("expert_gating_func", u(2)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_weights_scale", Value::F32(2.5)),
        ("expert_group_count", u(1)),
        ("expert_group_used_count", u(1)),
    ]
    .into_iter()
    .map(|(k, v)| (format!("glm_loop.{k}"), v))
    .chain([(
        "general.architecture".to_string(),
        Value::String("glm_loop".into()),
    )])
    .collect();
    assert_eq!(keys, want);
}

/// The index heads' turn, on bytes: of each head of six rows the first two move behind the other
/// four, `[a b c d e f]` to `[c d e f a b]`, no row broken and no row crossing a head; a
/// vector's values the same way, as one head. A source that is not whole heads, or of another
/// type or rank, is refused and left as it was.
#[test]
fn the_index_heads_are_written_with_the_roped_half_last() {
    let step = Step::IndexTail { head: 6, rope: 2 };
    let row = |r: u8| [r, 100 + r, r, 200 + r];
    let bytes = |rows: &[u8]| rows.iter().flat_map(|&r| row(r)).collect::<Vec<u8>>();
    let mut t = Normal {
        type_id: GgmlType::BF16.as_u32(),
        dims: vec![2, 12],
        bytes: bytes(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        scale: vec![],
    };
    step.apply("wq_b", &mut t).unwrap();
    assert_eq!(t.bytes, bytes(&[2, 3, 4, 5, 0, 1, 8, 9, 10, 11, 6, 7]));
    assert_eq!(t.dims, [2, 12]);
    let floats = |v: [f32; 6]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let mut t = Normal {
        type_id: GgmlType::F32.as_u32(),
        dims: vec![6],
        bytes: floats([0.5, 1.5, 2.5, 3.5, 4.5, 5.5]),
        scale: vec![],
    };
    step.apply("k_norm", &mut t).unwrap();
    assert_eq!(t.bytes, floats([2.5, 3.5, 4.5, 5.5, 0.5, 1.5]));
    for (type_id, dims) in [
        (GgmlType::BF16, vec![2, 11]),
        (GgmlType::F32, vec![2, 6]),
        (GgmlType::BF16, vec![12]),
        (GgmlType::MXFP8, vec![2, 12]),
    ] {
        let size = if type_id == GgmlType::F32 { 4 } else { 2 };
        let mut t = Normal {
            type_id: type_id.as_u32(),
            bytes: vec![7; dims.iter().product::<u64>() as usize * size],
            dims,
            scale: vec![],
        };
        let before = (t.dims.clone(), t.bytes.clone());
        let e = step.apply("wk", &mut t).unwrap_err();
        assert!(e.contains("wk") && e.contains("whole heads"), "{e}");
        assert_eq!((t.dims, t.bytes), before);
    }
}

/// The bytes of the toy folder's tensor `i` of `dtype` and `n` values: E4M3 codes of every
/// exponent, scales around the checkpoint's, and BF16 and F32 values no two neighbours share.
fn bytes(i: usize, dtype: Dtype, n: usize) -> Vec<u8> {
    let at = |j: usize| j * 37 + i * 11;
    match dtype {
        Dtype::F8E4M3 => (0..n)
            .map(|j| (at(j) % 256) as u8)
            .map(|b| if b & 0x7f == 0x7f { b ^ 1 } else { b })
            .collect(),
        Dtype::U8 => (0..n).map(|j| (110 + at(j) % 17) as u8).collect(),
        Dtype::Bf16 => (0..n)
            .flat_map(|j| (0x3c00 + (at(j) % 1021) as u16).to_le_bytes())
            .collect(),
        Dtype::F32 => (0..n)
            .flat_map(|j| (at(j) as f32 * 0.125).to_le_bytes())
            .collect(),
        other => panic!("{other:?}"),
    }
}

/// The toy folder on disk, opened as the quantizer's `--hf` source: every made tensor's bytes
/// against values computed here from the stored bytes, value by value: an FP8 weight's E4M3 byte
/// times `2^(scale - 127)`, the key half of `kv_b_proj` transposed within its head and the value
/// half as stored, the index heads turned, the experts stacked by id, and the vision tower left
/// out.
#[test]
fn the_toy_folder_s_values_reach_the_quantizer_in_the_program_s_layout() {
    let config = config(&TOY);
    let mut entries = stored(&config);
    entries.push((
        "model.visual.blocks.0.attn.proj.bias".into(),
        Dtype::Bf16,
        vec![4],
    ));
    let tensors: Vec<_> = entries
        .iter()
        .enumerate()
        .map(|(i, (name, dtype, shape))| {
            let data = bytes(i, *dtype, shape.iter().product());
            (name.clone(), dtype.name(), shape.clone(), data)
        })
        .collect();
    let dir = temp_dir("glm-loop-source");
    write_folder(&dir, &tensors, &config, &tokenizer("glm4"));
    let source = crate::quantize_source::open(&quantize::cli::HfInput {
        dir: dir.clone(),
        arch: None,
        drop: vec![],
        shard_gib: 48,
    })
    .unwrap();
    assert_eq!(source.architecture(), Some("glm_loop"));
    assert_eq!(
        source.value("tokenizer.ggml.pre"),
        Some(&Value::String("glm4".into()))
    );
    let sizes: BTreeMap<String, u64> = source
        .tensors()
        .into_iter()
        .map(|(_, t)| (t.name, t.nbytes))
        .collect();
    assert!(sizes.keys().all(|n| !n.contains("visual")));
    let made = |name: &str| source.read(name, 0..sizes[name]).unwrap().into_owned();
    let raw = |name: &str| &tensors.iter().find(|t| t.0 == name).unwrap().3;
    // The value of a stored FP8 weight at `[row, col]` as the BF16 bytes that hold it.
    let value = |name: &str, cols: usize, row: usize, col: usize| -> [u8; 2] {
        let b = raw(name)[row * cols + col];
        let s = raw(&format!("{name}_scale_inv"))[row * (cols / 32) + col / 32];
        let (exp, man) = (i32::from(b >> 3 & 15), f64::from(b & 7));
        let e4m3 = match exp {
            0 => man * 2f64.powi(-9),
            _ => (1.0 + man / 8.0) * 2f64.powi(exp - 7),
        };
        let sign = if b & 0x80 == 0 { 1.0 } else { -1.0 };
        let v = (sign * e4m3 * 2f64.powi(i32::from(s) - 127)) as f32;
        assert_eq!(v.to_bits() & 0xffff, 0);
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    };
    let grid = |rows: usize, cols: usize, at: &dyn Fn(usize, usize) -> [u8; 2]| -> Vec<u8> {
        (0..rows)
            .flat_map(|r| (0..cols).flat_map(move |c| at(r, c)))
            .collect()
    };
    let s = &TOY;
    let hf = |b: usize, rest: &str| format!("model.language_model.layers.{b}.{rest}");

    // As stored: a weight, and a stack's experts in id order.
    let name = hf(1, "self_attn.q_a_proj.weight");
    let want = grid(s.q_lora, s.hidden, &|r, c| value(&name, s.hidden, r, c));
    assert_eq!(made("blk.1.attn_q_a.weight"), want);
    let mut want = vec![];
    for x in 0..s.experts {
        let name = hf(4, &format!("mlp.experts.{x}.down_proj.weight"));
        want.extend(grid(s.hidden, s.expert_ff, &|r, c| {
            value(&name, s.expert_ff, r, c)
        }));
    }
    assert_eq!(made("blk.4.ffn_down_exps.weight"), want);

    // kv_b: head `h`'s key row `r` at the latent `c`, and its value row `r`.
    let name = hf(3, "self_attn.kv_b_proj.weight");
    let (rank, per) = (s.kv_lora, s.nope + s.v_head);
    let mut key = vec![];
    let mut val = vec![];
    for h in 0..s.heads {
        key.extend(grid(rank, s.nope, &|c, r| {
            value(&name, rank, h * per + r, c)
        }));
        val.extend(grid(s.v_head, rank, &|r, c| {
            value(&name, rank, h * per + s.nope + r, c)
        }));
    }
    assert_eq!(made("blk.3.attn_k_b.weight"), key);
    assert_eq!(made("blk.3.attn_v_b.weight"), val);

    // The index heads: value `j` of a head is the stored `(j + rope) mod head`.
    let turn = |r: usize| r / s.index_dim * s.index_dim + (r % s.index_dim + s.rope) % s.index_dim;
    for (rest, stem, rows, cols) in [
        ("wq_b", "attn_q_b", s.index_heads * s.index_dim, s.q_lora),
        ("wk", "attn_k", s.index_dim, s.hidden),
    ] {
        let name = hf(2, &format!("self_attn.indexer.{rest}.weight"));
        let want = grid(rows, cols, &|r, c| value(&name, cols, turn(r), c));
        assert_eq!(
            made(&format!("blk.2.indexer.{stem}.weight")),
            want,
            "{rest}"
        );
    }
    for part in ["weight", "bias"] {
        let data = raw(&hf(2, &format!("self_attn.indexer.k_norm.{part}")));
        let want: Vec<u8> = (0..s.index_dim)
            .flat_map(|j| [0, 0, data[turn(j) * 2], data[turn(j) * 2 + 1]])
            .collect();
        assert_eq!(
            made(&format!("blk.2.indexer.k_norm.{part}")),
            want,
            "{part}"
        );
    }
    // The next-token layer is the block after the last; a damp gate is widened.
    assert_eq!(
        &made("blk.6.nextn.eh_proj.weight"),
        raw(&hf(6, "eh_proj.weight"))
    );
    let gate = raw("loop_region_gate_1_1.weight");
    let want: Vec<u8> = gate.chunks(2).flat_map(|b| [0, 0, b[0], b[1]]).collect();
    assert_eq!(made("loop_gate.1.weight"), want);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A folder that is not the config's is refused by the tensor: one missing, one of another
/// shape, an indexer on a layer that shares another's, and a stem no layer has. A folder that
/// stores its matrices BF16, with no quantization config, is read as well.
#[test]
fn a_folder_of_another_shape_is_refused_by_tensor() {
    let config = config(&TOY);
    let base = stored(&config);
    let layer = |b: usize, rest: &str| format!("model.language_model.layers.{b}.{rest}");
    let without = |name: &str| -> Entries {
        let kept: Entries = base.iter().filter(|t| t.0 != name).cloned().collect();
        assert_eq!(kept.len() + 1, base.len(), "{name}");
        kept
    };
    for name in [
        "loop_region_gate_1_1.bias".to_string(),
        layer(6, "self_attn.indexer.k_norm.bias"),
        layer(6, "shared_head.norm.weight"),
        layer(2, "mlp.gate.e_score_correction_bias"),
    ] {
        let e = refusal(&config, &without(&name));
        assert!(e.contains(&name) && e.contains("missing"), "{e}");
    }
    let name = layer(2, "mlp.gate.weight");
    let mut other = without(&name);
    other.push((name.clone(), Dtype::Bf16, vec![TOY.experts, TOY.hidden / 2]));
    let e = refusal(&config, &other);
    assert!(e.contains(&name) && e.contains("[4, 32]"), "{e}");
    for name in [
        layer(1, "self_attn.indexer.weights_proj.weight"),
        layer(2, "self_attn.q_norm.weight"),
        layer(7, "input_layernorm.weight"),
        "loop_region_gate_1_2.weight".to_string(),
    ] {
        let mut more = base.clone();
        more.push((name.clone(), Dtype::Bf16, vec![32, 64]));
        let e = refusal(&config, &more);
        assert!(
            e.contains(&name) && e.contains("no layer of this config"),
            "{e}"
        );
    }

    let mut plain = config.clone();
    plain.as_object_mut().unwrap().remove("quantization_config");
    let entries = stored(&plain);
    assert!(entries.iter().all(|t| !t.0.ends_with("_scale_inv")));
    let p = plan(&plain, &entries).unwrap();
    assert_eq!(p.planned.len(), plan(&config, &base).unwrap().planned.len());
}

/// A config the program does not run is refused by its key.
#[test]
fn a_config_of_another_shape_is_refused_by_key() {
    let edit = |key: &str, value: Json| {
        let mut c = config(&TOY);
        c["text_config"][key] = value;
        Checkpoint::parse(&c).unwrap_err().to_string()
    };
    for (key, value, want) in [
        ("loop_coda_layers", json!(3), "loop_layers is 2 between"),
        (
            "indexer_types",
            json!(["shared", "full", "full", "full", "full", "full"]),
            "entry 0 is \"shared\"",
        ),
        ("indexer_types", json!(["full"]), "holds 1 entries"),
        (
            "layer_types",
            json!(["indexed_attention", "x", "x", "x", "x", "x"]),
            "entry 1 is \"x\"",
        ),
        ("first_k_dense_replace", json!(2), "entry 1 is \"sparse\""),
        ("qk_head_dim", json!(19), "qk_nope_head_dim 10"),
        ("index_head_dim", json!(8), "no wider than the 8"),
        ("num_experts_per_tok", json!(5), "exceeds n_routed_experts"),
        ("rope_interleave", json!(false), "rope_interleave"),
        (
            "indexer_rope_interleave",
            json!(false),
            "indexer_rope_interleave",
        ),
        ("scoring_func", json!("softmax"), "scoring_func"),
        ("n_group", json!(2), "n_group"),
        (
            "loop_cycles",
            json!(0),
            "loop_cycles must be a positive u32",
        ),
        ("a_new_key", json!(1), "a_new_key"),
        (
            "rope_parameters",
            json!({"mrope_section": [1, 1, 1], "partial_rotary_factor": 1.0,
                "rope_theta": 1e6, "rope_type": "default"}),
            "mrope_section is not three axes",
        ),
    ] {
        let e = edit(key, value);
        assert!(e.contains(want), "{key}: {e}");
    }
}
