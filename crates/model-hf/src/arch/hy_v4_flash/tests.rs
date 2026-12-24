//! The Hy4.1-flash map's gates, host only: the released config and the names, dtypes and shapes of
//! the released folder's 1,968 tensors, held to the tensors and the keys of a GGUF llama.cpp's
//! converter wrote of the same folder; each move on values; and every refusal by name.

use gguf::GgmlType::{BF16, F32};
use hf::quant_config::Config;
use serde_json::json;

use super::*;
use crate::folder::{self, Keep, Make, Planned};
use crate::test_support::{Entries, entries, gguf_tensors, json as fixture, key_json};

const TABLE: &str = "per_layer_token_embd.weight";

fn config() -> Json {
    fixture("checkpoint-headers/hy4.1-flash.config.json.gz")
}

fn released() -> Entries {
    entries(&fixture("checkpoint-headers/hy4.1-flash.tensors.json.gz"))
}

fn checkpoint() -> Checkpoint {
    Checkpoint::parse(&config()).unwrap()
}

/// The skipped tensors, each with why.
type Skipped = BTreeMap<String, String>;

/// The plan of a folder of `entries`, and what it skips.
fn plan(entries: &Entries) -> Result<(Vec<Planned<Step>>, Skipped), folder::Error> {
    let ck = checkpoint();
    let config = Config::parse(&config(), None).unwrap();
    let out = folder::plan_tensors(&ck, &config, entries, false, Keep::InPlace)?;
    Ok((out.planned, out.skipped))
}

/// A refusal of the plan of the released tensors with `edit` applied, as text.
fn refused(edit: impl FnOnce(&mut Entries)) -> String {
    let mut entries = released();
    edit(&mut entries);
    match plan(&entries) {
        Ok(_) => panic!("the plan was not refused"),
        Err(e) => e.to_string(),
    }
}

/// A refusal of the config with `text_config` changed by `edit`, as text.
fn config_refused(edit: impl FnOnce(&mut Json)) -> String {
    let mut c = config();
    edit(&mut c["text_config"]);
    match Checkpoint::parse(&c) {
        Ok(_) => panic!("the config was not refused"),
        Err(e) => e.to_string(),
    }
}

/// Every tensor of the converter's GGUF but the n-gram rows comes out at its name and dims, no
/// other does, and each of the folder's tensors is read or skipped.
#[test]
fn the_released_folder_makes_the_converters_tensors() {
    let entries = released();
    let (planned, skipped) = plan(&entries).unwrap();
    let mut want = gguf_tensors(&fixture("checkpoint-headers/hy4.1-flash.gguf.json.gz"));
    assert!(want.remove(TABLE).is_some());
    let mut sources = 0;
    let mut halves = 0;
    for p in &planned {
        let (mut dims, _) = want
            .remove(&p.decl.name)
            .unwrap_or_else(|| panic!("{} is not a tensor of the GGUF", p.decl.name));
        // The converter writes four dims, the unused ones 1.
        while dims.len() > 1 && dims.last() == Some(&1) {
            dims.pop();
        }
        assert_eq!(p.decl.dims, dims, "{}", p.decl.name);
        let ty = GgmlType::from_u32(p.decl.type_id);
        let matrix = p.decl.dims.len() > 1
            && ![
                "hc_",
                "engram_gate",
                "engram_kv_b",
                "engram_lookup",
                "indexer.proj",
                "compressor",
                "ffn_gate_inp",
            ]
            .iter()
            .any(|s| p.decl.name.contains(s));
        assert_eq!(ty, if matrix { BF16 } else { F32 }, "{}", p.decl.name);
        let Make::Tensor(m) = &p.make else {
            panic!("{}: not a mapped tensor", p.decl.name);
        };
        // The second tensor of a source that makes two.
        if p.decl.name.contains("attn_v_b") || p.decl.name.contains("ffn_up_exps") {
            halves += 1;
        } else {
            sources += m.sources.len();
        }
    }
    assert!(want.is_empty(), "not made: {:?}", want.keys());
    assert_eq!(halves, 42 + 41);
    assert_eq!(sources + skipped.len(), entries.len());
}

/// The tensors made of more than one stored tensor, or of a part of one, each by its move and its
/// sources in order: two halves of one source have one shape, so the dims above cannot tell them
/// apart. The halves and the products were held to the converter's values on ranged reads of the
/// folder. Mutants: the two halves of a source swapped, a site's value projection first.
#[test]
fn each_part_is_its_own_half_and_each_row_its_own_source() {
    let (planned, _) = plan(&released()).unwrap();
    let made = |name: &str| {
        let p = planned.iter().find(|p| p.decl.name == name).unwrap();
        let Make::Tensor(m) = &p.make else {
            panic!("{name}: not a mapped tensor");
        };
        let of = |s: &String| s.rsplit("engram_layer.").next().unwrap().to_string();
        (
            m.steps.clone(),
            m.sources.iter().map(of).collect::<Vec<_>>(),
        )
    };
    let half = |at| vec![Step::Rows { rows: 1536, at }];
    let experts = "model.layers.2.mlp.experts.gate_up_proj".to_string();
    assert_eq!(
        made("blk.2.ffn_gate_exps.weight"),
        (half(0), vec![experts.clone()])
    );
    assert_eq!(made("blk.2.ffn_up_exps.weight"), (half(1), vec![experts]));
    for (l, heads) in [(1, 32), (2, 64)] {
        let (nope, v) = (192, 256);
        let fused = vec![format!("model.layers.{l}.self_attn.kv_b_proj.weight")];
        assert_eq!(
            made(&format!("blk.{l}.attn_k_b.weight")),
            (
                vec![Step::Half(kimi_k3::Step::KeyHalf { heads, nope, v })],
                fused.clone()
            )
        );
        assert_eq!(
            made(&format!("blk.{l}.attn_v_b.weight")),
            (
                vec![Step::Half(kimi_k3::Step::ValueHalf { heads, nope, v })],
                fused
            )
        );
    }
    let (steps, rows) = made("blk.11.engram_kv.weight");
    assert_eq!(steps, [Step::Joined]);
    assert_eq!(rows[0], "key_projs.0.weight");
    assert_eq!(rows[3..], ["key_projs.3.weight", "value_proj.weight"]);
    let (steps, pairs) = made("blk.11.engram_gate.weight");
    assert_eq!(steps, [Step::Pairs]);
    assert_eq!(pairs[2..4], ["norm_key.1.weight", "norm_query.1.weight"]);
}

/// The keys are the converter's, value for value, the token map apart, which the folder's token
/// table gives.
#[test]
fn the_config_makes_the_converters_keys() {
    let ck = checkpoint();
    let mut tokens = vec![0i32; 120_818];
    tokens[7] = 92_619;
    let mut keys = trunk::header(ARCH, &ck.keys);
    let mut hash = ck.hash_keys(&tokens).unwrap();
    let (name, Value::Array(map)) = hash.pop().unwrap() else {
        panic!("the token map is not a list");
    };
    assert_eq!(name, "hy_v4_flash.engram.token_map");
    assert_eq!(map.len(), 120_832);
    assert_eq!(map[..2], [Value::I32(0), Value::I32(0)]);
    assert_eq!(map[7], Value::I32(92_619));
    assert_eq!(map[120_818], Value::I32(120_818));
    keys.extend(hash);
    let made: BTreeMap<String, Json> = keys
        .iter()
        .filter(|(k, _)| k.starts_with(ARCH))
        .map(|(k, v)| (k.clone(), key_json(v)))
        .collect();
    let want = fixture("checkpoint-headers/hy4.1-flash.gguf.json.gz");
    let want: BTreeMap<String, Json> = want["keys"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    assert_eq!(
        made.keys().collect::<Vec<_>>(),
        want.keys().collect::<Vec<_>>()
    );
    for (k, v) in &want {
        assert_eq!(&made[k], v, "{k}");
    }
}

/// A site's rows are its buckets' sizes together: the skipped tables' shapes are the header's.
#[test]
fn a_sites_buckets_cover_its_rows() {
    let ck = checkpoint();
    for (name, _, shape) in released() {
        let Some(l) = name
            .strip_suffix(&format!(".{SITE_ROWS}"))
            .and_then(|l| l.strip_prefix("model.layers."))
        else {
            continue;
        };
        let site = ck.sites.iter().find(|s| s.layer.to_string() == l).unwrap();
        assert_eq!(shape, [site.sizes.iter().sum::<u64>() as usize, ck.row]);
    }
}

fn normal(ty: GgmlType, dims: &[u64], bytes: Vec<u8>) -> Normal {
    Normal {
        type_id: ty.as_u32(),
        dims: dims.to_vec(),
        bytes,
        ..Normal::default()
    }
}

#[test]
fn the_moves_cut_join_and_multiply() {
    // Two experts of two gate rows and two up rows of one value: 2 bytes a row.
    let both = || normal(BF16, &[1, 4, 2], (0..16).collect());
    let mut gate = both();
    Step::Rows { rows: 2, at: 0 }.apply("g", &mut gate).unwrap();
    assert_eq!(
        gate,
        normal(BF16, &[1, 2, 2], vec![0, 1, 2, 3, 8, 9, 10, 11])
    );
    let mut up = both();
    Step::Rows { rows: 2, at: 1 }.apply("u", &mut up).unwrap();
    assert_eq!(
        up,
        normal(BF16, &[1, 2, 2], vec![4, 5, 6, 7, 12, 13, 14, 15])
    );
    let mut other = both();
    let e = Step::Rows { rows: 3, at: 0 }
        .apply("g", &mut other)
        .unwrap_err();
    assert!(e.contains("g: ") && e.contains("[1, 4, 2]"), "{e}");
    assert_eq!(other, both());

    let mut rows = normal(BF16, &[1, 2, 2], (0..8).collect());
    Step::Joined.apply("kv", &mut rows).unwrap();
    assert_eq!(rows, normal(BF16, &[1, 4], (0..8).collect()));

    let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut pairs = normal(F32, &[2, 1, 4], f(&[1., 2., 3., 4., 5., 6., 7., 8.]));
    Step::Pairs.apply("gate", &mut pairs).unwrap();
    assert_eq!(pairs, normal(F32, &[2, 2], f(&[3., 8., 35., 48.])));
    let mut odd = normal(F32, &[2, 1, 3], f(&[0.; 6]));
    let e = Step::Pairs.apply("gate", &mut odd).unwrap_err();
    assert!(e.contains("in pairs") && e.contains("[2, 1, 3]"), "{e}");
}

#[test]
fn another_folder_is_refused_by_name() {
    let sink = "model.layers.5.self_attn.learnable_sink_param";
    let e = refused(|t| t.retain(|(n, ..)| n != sink));
    assert!(e.contains(sink) && e.contains("missing"), "{e}");
    let e = refused(|t| {
        let at = t.iter().position(|(n, ..)| n == sink).unwrap();
        t[at].2 = vec![64];
    });
    assert!(e.contains(sink) && e.contains("[64]"), "{e}");
    let e = refused(|t| t.push(("model.layers.5.extra.weight".into(), Dtype::Bf16, vec![4])));
    assert!(e.contains("model.layers.5.extra.weight"), "{e}");
}

#[test]
fn another_config_is_refused_by_key() {
    type Edit = fn(&mut Json);
    let cases: [(&str, Edit); 9] = [
        ("swa_pattern", |c| c["swa_pattern"][2] = json!(0)),
        ("layer_types", |c| c["layer_types"][3] = json!("full")),
        ("indexer_types", |c| c["indexer_types"][9] = json!("shared")),
        ("mlp_layer_types", |c| {
            c["mlp_layer_types"][1] = json!("dense")
        }),
        ("window_size", |c| c["window_size"] = json!([511, 1])),
        ("index_topk", |c| c["index_topk"] = json!(1024)),
        ("engram_layer_head_vocab_sizes", |c| {
            c["engram_layer_head_vocab_sizes"]["12"] = json!([[7, 11]]);
        }),
        ("gated_mla", |c| c["gated_mla"] = json!(false)),
        ("a_new_key", |c| c["a_new_key"] = json!(1)),
    ];
    for (key, edit) in cases {
        let e = config_refused(edit);
        assert!(e.contains(key), "{key}: {e}");
    }
}

#[test]
fn a_token_table_past_the_vocabulary_is_refused() {
    let ck = checkpoint();
    for tokens in [vec![], vec![0; 120_833], vec![3, -1]] {
        let e = ck.hash_keys(&tokens).unwrap_err().to_string();
        assert!(e.contains(SITE_TOKENS), "{e}");
    }
}
