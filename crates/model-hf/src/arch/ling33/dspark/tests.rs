use std::path::Path;

use gguf::quant::dequant_row;
use gguf::{GgmlType, Split};
use model::arch::ling33::dspark as reader;
use serde_json::json;

use super::super::tests::{REAL, Shape, TOY, bytes, config as target};
use super::*;
use crate::folder::{self, Keep};
use crate::test_support::{Stored as Raw, temp_dir, tokenizer, write_folder};

/// The bundle's config over the target `t`'s: its `dspark_config` and the two keys that say what it is.
fn bundle(t: &Shape, own: Json) -> Json {
    let mut c = target(t);
    let root = c.as_object_mut().unwrap();
    root.insert("dspark_config".into(), own);
    root.insert(
        "dspark_bundle_format".into(),
        json!("namespaced_safetensors"),
    );
    root.insert("dspark_bundle_version".into(), json!(1));
    c
}

/// The released draft's `dspark_config`, whole.
fn real() -> Json {
    let own = json!({
        "architectures": ["LingV3ForCausalLMDSparkMLA"], "attention_type": "mla",
        "num_hidden_layers": 3, "num_attention_heads": 64, "num_target_layers": 72,
        "target_layer_ids": [55, 63, 71], "first_k_dense_replace": 0, "layer_group_size": 1,
        "num_nextn_predict_layers": 0, "block_size": 5, "mask_token_id": 156_894,
        "markov_rank": 256, "markov_head_type": "vanilla", "confidence_head_with_markov": true,
        "quantization_config": null, "confidence_head_pre_norm": true, "swa_window_size": 2048,
        "num_experts": 128, "num_experts_per_tok": 4, "num_key_value_heads": 64,
        "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128,
    });
    bundle(&REAL, own)
}

/// A draft of the toy target small enough to write: two stages of four experts in two groups.
fn toy() -> Json {
    let own = json!({
        "architectures": ["LingV3ForCausalLMDSparkMLA"], "attention_type": "mla",
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_target_layers": 4,
        "target_layer_ids": [1, 3], "first_k_dense_replace": 0, "layer_group_size": 1,
        "num_nextn_predict_layers": 0, "block_size": 3, "mask_token_id": 6,
        "markov_rank": 32, "markov_head_type": "vanilla", "confidence_head_with_markov": true,
        "quantization_config": null, "confidence_head_pre_norm": true, "swa_window_size": 16,
        "num_experts": 4, "num_experts_per_tok": 1, "num_key_value_heads": 2,
        "q_lora_rank": 128, "kv_lora_rank": 128, "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32, "v_head_dim": 64,
    });
    let mut c = bundle(&TOY, own);
    // Whole super-blocks in the down stack's rows, as the released one's.
    c["text_config"]["moe_intermediate_size"] = json!(256);
    c
}

fn plan(config: &Json) -> Result<folder::Planning<kimi_k3::Step>, folder::Error> {
    let map = Checkpoint::parse(config)?;
    let entries = map.stored().unwrap().tensors;
    let quant = map.quant_config(Path::new("."))?;
    folder::plan_tensors(&map, &quant, &entries, false, Keep::Source)
}

/// The released bundle: the tensors and bytes of its one shard's header (`draft_model.safetensors`,
/// 12,857,353,806 B: 1,212 tensors, a header of 151,116 B with its length word, and one alignment-free
/// body), and the file they become is, name by name and dim by dim, the one the reader states.
#[test]
fn the_released_bundle_s_table_is_its_folder_and_the_reader_s_file() {
    let config = real();
    let entries = Checkpoint::parse(&config)
        .unwrap()
        .stored()
        .unwrap()
        .tensors;
    let body: usize = entries
        .iter()
        .map(|(_, d, s)| d.size() * s.iter().product::<usize>())
        .sum();
    assert_eq!(entries.len(), 3 * (2 + 8 + 2 + 3 + 3 * 128) + 7);
    assert_eq!(body + 151_116, 12_857_353_806);

    let made: BTreeMap<String, (Vec<u64>, u32)> = plan(&config)
        .unwrap()
        .planned
        .into_iter()
        .map(|t| (t.decl.name, (t.decl.dims, t.decl.type_id)))
        .collect();
    let hp = read_header(&config);
    let stated = reader::tensors(&hp);
    assert_eq!(made.len(), stated.len());
    for t in stated {
        let (dims, ty) = &made[&t.name];
        assert_eq!(*dims, t.dims, "{}", t.name);
        // What the reader wants F32 is made so; the rest is BF16 for the quantizer.
        let want = match t.ty {
            reader::Ty::F32 => GgmlType::F32,
            _ => GgmlType::BF16,
        };
        assert_eq!(*ty, want.as_u32(), "{}", t.name);
    }
}

/// The file `config`'s bundle becomes, header and declarations alone, read by the reader.
fn read_header(config: &Json) -> reader::Hparams {
    let decls = plan(config).unwrap().planned.into_iter().map(|t| t.decl);
    let keys = Checkpoint::parse(config).unwrap().header_keys();
    let layout = gguf::write::Layout::new(&keys, decls.collect()).unwrap();
    reader::Hparams::read(&Split::header_only("draft.gguf".into(), &layout).unwrap()).unwrap()
}

/// Every hyperparameter of the released bundle, read back from the header the map writes: each tap one
/// layer past the config's, the last the target's layer count.
#[test]
fn the_released_bundle_s_header_reads_back() {
    let hp = read_header(&real());
    assert_eq!((hp.n_layer, hp.n_embd, hp.n_head), (3, 4096, 64));
    assert_eq!(hp.target_layers, [56, 64, 72]);
    assert_eq!((hp.block_size, hp.mask_token), (5, 156_894));
    assert_eq!((hp.window, hp.n_ctx_train), (2048, 1_048_576));
    assert_eq!((hp.rope_base, hp.rms_eps), (2e7, 1e-6));
    assert_eq!((hp.n_vocab, hp.markov_rank), (157_184, 256));
    assert!(hp.sample_from_anchor);
    let e = &hp.experts;
    assert_eq!((e.n_expert, e.n_used), (128, 4));
    assert!(e.weights_norm && e.groups.is_some());
    reader::shape(&hp).check().unwrap();
}

/// The toy folder's tensors with bytes no two neighbours share.
fn toy_tensors(config: &Json) -> Vec<Raw> {
    let entries = Checkpoint::parse(config).unwrap().stored().unwrap().tensors;
    entries
        .iter()
        .enumerate()
        .map(|(i, (name, dtype, shape))| {
            let data = bytes(i, *dtype, shape.iter().product());
            (name.clone(), dtype.name(), shape.clone(), data)
        })
        .collect()
}

/// A bundle has no tokenizer: the one [`write_folder`] writes is taken out again.
fn write_bundle(dir: &Path, tensors: &[Raw], config: &Json) {
    write_folder(dir, tensors, config, &tokenizer("bailingmoe2"));
    for file in [
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    ] {
        std::fs::remove_file(dir.join(file)).unwrap();
    }
}

/// The toy bundle on disk through the quantizer to a file, and the file through the reader's own check: a
/// type, a dim, a name or a key either side does not have fails here. Then values: a matrix the file holds
/// in Q8_0 against the stored ones within its step, the split up-projection's two halves at one head, row
/// and column, the experts stacked by id, and the roped rows where the checkpoint has them.
#[test]
fn the_toy_bundle_reaches_the_reader_through_the_quantizer() {
    let config = toy();
    let tensors = toy_tensors(&config);
    let dir = temp_dir("ling33-dspark-source");
    let folder = dir.join("hf");
    std::fs::create_dir(&folder).unwrap();
    write_bundle(&folder, &tensors, &config);
    let out = dir.join("draft.gguf");
    // The rules the released file is written with: Q4_K_M alone types one down stack Q6_K, which the
    // draft's leg does not run.
    let rules = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/quant-rules/ling33-dspark.rules"
    );
    let args = ["--cpu", "--tensor-type-file", rules, "--hf"]
        .map(String::from)
        .into_iter()
        .chain([folder.display().to_string(), out.display().to_string()])
        .chain(["Q4_K_M".to_string()]);
    let quantize::cli::Parsed::Run(args) = quantize::cli::parse(args).unwrap() else {
        panic!("not a run");
    };
    let quantize::cli::Input::Hf(input) = &args.input else {
        panic!("not a folder's run");
    };
    let source = crate::quantize_source::open(input).unwrap();
    assert_eq!(source.architecture(), Some("dflash"));
    let prep = quantize::run::prepare_from(&args, source).unwrap();
    let mut host = quantize::host::HostBackend::new();
    let done = quantize::run(&args, prep, &mut host, &mut |_| {}).unwrap();
    let file = Split::open(&done.files[0]).unwrap();

    let hp = reader::Hparams::read(&file).unwrap();
    reader::check(&file, &hp).unwrap();
    assert_eq!(hp.target_layers, [2, 4]);

    let made = |name: &str| -> Vec<f32> {
        let (_, t) = file.find(name).unwrap();
        let mut out = vec![0f32; t.dims.iter().product::<u64>() as usize];
        dequant_row(t.ty, file.data(name).unwrap(), &mut out).unwrap();
        out
    };
    let raw = |name: &str, i: usize| {
        let b = &tensors.iter().find(|t| t.0 == name).unwrap().3[i * 2..i * 2 + 2];
        f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
    };
    // The stored values lie in 2^-7..2: a Q8_0 step is at most a 127th of the block's largest.
    let near =
        |a: f32, b: f32, what: &str| assert!((a - b).abs() <= 0.5 * 2.0 / 127.0, "{what}: {a} {b}");
    let at = "dspark.layers.1.attention.";
    let (heads, nope, rope, v, rank) = (2, 32, 32, 64, 128);
    let (key, value) = (made("blk.1.attn_k_b.weight"), made("blk.1.attn_v_b.weight"));
    let (h, r, c) = (1, 5, 77);
    let fused = format!("{at}kv_b_proj.weight");
    let row = |r: usize| (h * (nope + v) + r) * rank + c;
    near(
        key[(h * rank + c) * nope + r],
        raw(&fused, row(r)),
        "a key half",
    );
    near(
        value[(h * v + r) * rank + c],
        raw(&fused, row(nope + r)),
        "a value half",
    );
    // Head 1's roped rows, at the checkpoint's own places.
    let q_b = made("blk.1.attn_q_b.weight");
    for r in [nope, nope + 1, nope + rope - 1] {
        let i = ((nope + rope) + r) * rank + c;
        near(
            q_b[i],
            raw(&format!("{at}q_b_proj.weight"), i),
            "a roped row",
        );
    }
    assert_eq!(heads * (nope + rope) * rank, q_b.len());
    // Expert 2 of the down stack; a Q4_K_M file keeps it wide enough to tell the experts apart.
    let (_, down) = file.find("blk.0.ffn_down_exps.weight").unwrap();
    assert_eq!(down.dims, [256, 256, 4]);
    let down = made("blk.0.ffn_down_exps.weight");
    let mean = |x: &dyn Fn(usize) -> f32| (0..65_536).map(x).sum::<f32>() / 65_536.0;
    let of = |e: usize| format!("dspark.layers.0.mlp.experts.{e}.down_proj.weight");
    for e in 0..4 {
        let (got, want) = (mean(&|i| down[e * 65_536 + i]), mean(&|i| raw(&of(e), i)));
        assert!((got - want).abs() < 0.02, "expert {e}: {got} {want}");
    }
    // The Markov tables stay as stored.
    let w2 = made("markov_w2.weight");
    assert!((0..w2.len()).all(|i| w2[i] == raw("dspark.markov_head.markov_w2.weight", i)));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A draft's folder is no model to open: it is refused by what it is, before a tokenizer is looked for.
#[test]
fn a_bundle_opens_as_no_model() {
    let config = toy();
    let dir = temp_dir("ling33-dspark-open");
    write_bundle(&dir, &toy_tensors(&config), &config);
    assert_eq!(
        folder::model_type(&dir).unwrap(),
        "LingV3ForCausalLMDSparkMLA"
    );
    let why = match folder::open(&dir) {
        Ok(_) => panic!("opened"),
        Err(e) => e.to_string(),
    };
    assert!(why.contains("a draft's folder"), "{why}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Each of these configs is another draft's or no draft's: refused by the key.
#[test]
fn a_switch_the_stages_do_not_run_is_refused_by_its_key() {
    for (key, v) in [
        ("attention_type", json!("kda")),
        ("markov_head_type", json!("gated")),
        ("confidence_head_with_markov", json!(false)),
        ("confidence_head_pre_norm", json!(false)),
        ("sample_from_anchor", json!(false)),
        ("num_target_layers", json!(71)),
        ("target_layer_ids", json!([55, 63, 72])),
        ("target_layer_ids", json!([63, 55, 71])),
        ("block_size", json!(1)),
        ("mask_token_id", json!(157_184)),
        ("num_key_value_heads", json!(1)),
        ("num_experts", json!(127)),
        ("num_experts_per_tok", json!(65)),
        ("quantization_config", json!({"quant_method": "fp8"})),
        ("a_new_switch", json!(true)),
    ] {
        let mut c = real();
        c["dspark_config"][key] = v.clone();
        let why = Checkpoint::parse(&c).err().map(|e| e.to_string());
        assert!(
            why.as_ref().is_some_and(|w| w.contains(key)),
            "{key} = {v}: {why:?}"
        );
    }
    let mut c = real();
    c["dspark_bundle_version"] = json!(2);
    let why = Checkpoint::parse(&c).unwrap_err().to_string();
    assert!(why.contains("dspark_bundle_version"), "{why}");
}

/// A folder that lacks a tensor or holds one more is refused by the tensor's name.
#[test]
fn a_folder_that_is_not_the_table_is_refused_by_the_tensor() {
    let config = toy();
    let map = Checkpoint::parse(&config).unwrap();
    let entries = map.stored().unwrap().tensors;
    let refusal = |entries: &[(String, Dtype, Vec<usize>)]| {
        let list: Vec<(&str, &[usize])> =
            entries.iter().map(|e| (e.0.as_str(), &e.2[..])).collect();
        map.map(&list).err().expect("refused").to_string()
    };
    let why = refusal(&entries[1..]);
    assert!(
        why.contains(&entries[0].0) && why.contains("missing"),
        "{why}"
    );
    let mut more = entries;
    more.push((
        "dspark.layers.2.input_layernorm.weight".into(),
        Dtype::Bf16,
        vec![256],
    ));
    let why = refusal(&more);
    assert!(
        why.contains("dspark.layers.2.input_layernorm.weight"),
        "{why}"
    );
}
